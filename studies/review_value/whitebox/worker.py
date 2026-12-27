"""Standalone offline Qwen3 replay worker. No imports from the checkout."""

import gzip
import hashlib
import io
import json
import math
import os
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import combinations, groupby
from pathlib import Path

import numpy as np

PLAN = "1749d296e60f81e5ca0bc0662a9b5a339495d7d684a5dd8074b421f6f41a1ac3"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ATTESTATION = "6c031a9ef81bcf15befc96d8588945eaa8a27bdd1e82d9fc18509e680f0591bf"
NO, YES = 5664, 14080
LAYERS, WIDTH, VOCAB = 36, 4096, 151936
MAX_TOKENS = 16384
MAX_SEQUENCES = 96
WAVES = 8
OFFSETS = (1, 3, 5)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(obj):
    return sha(encode(obj))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, raw):
    """Write once, including during recovery. Never overwrite a completed block."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(digest(path) == sha(raw), "Refuse to change an existing artifact")
        return
    temp = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    with temp.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    require(not path.exists(), "Concurrent delivery")
    temp.rename(path)


def prompt(row):
    return tuple(row["ids"][: row["start"]])


def groups(rows):
    for _, entries in groupby(rows, key=prompt):
        yield list(entries)


def indices(rows):
    first, pairs = [], []
    start = 0
    for group in groups(rows):
        first.append(start)
        pairs.extend(combinations(range(start, start + len(group)), 2))
        start += len(group)
    return first, pairs


def validate(rows):
    require(type(rows) is list and 1 <= len(rows) <= 8700, "Invalid replay count")
    for r in rows:
        require(type(r) is dict and set(r) == {"ids", "start"}, "Unexpected field")
        ids, start = r["ids"], r["start"]
        require(
            type(ids) is list
            and type(start) is int
            and 1 <= start <= len(ids) - 5
            and len(ids) <= 8192,
            "Invalid prompt or prefix length",
        )
        require(all(type(t) is int and 0 <= t < VOCAB for t in ids), "Invalid token ID")
    require(len({tuple(r["ids"]) for r in rows}) == len(rows), "Duplicate prefix")
    seen = set()
    for group in groups(rows):
        k = prompt(group[0])
        require(k not in seen and len(group) <= 3, "Unaligned or oversized prompt group")
        seen.add(k)
    require(len(seen) <= 2900, "Invalid prompt count")


def pack(rows):
    validate(rows)
    payload = dict(rows=rows, inputs=fingerprint(rows), worker=digest(Path(__file__)), plan=PLAN)
    return gzip.compress(encode(payload), compresslevel=3, mtime=0)


def unpack(payload):
    data = json.loads(gzip.decompress(payload))
    require(
        set(data) == {"rows", "inputs", "worker", "plan"}
        and data["plan"] == PLAN
        and data["worker"] == digest(Path(__file__)),
        "Replay software changed",
    )
    rows = data["rows"]
    validate(rows)
    require(fingerprint(rows) == data["inputs"], "Input checksum")
    return rows


def batches(rows):
    """Never separate exact-prompt pairs. Causal attention never crosses batch rows."""
    batch, width = [], 0
    for group in groups(rows):
        longest = max(len(r["ids"]) for r in group)
        n = len(batch) + len(group)
        if batch and (n > MAX_SEQUENCES or n * max(width, longest) > MAX_TOKENS):
            yield batch
            batch, width = [], 0
        batch.extend(group)
        width = max(width, longest)
    if batch:
        yield batch


def blocks(rows):
    block = []
    for batch in batches(rows):
        block.append(batch)
        if len(block) == WAVES:
            yield block
            block = []
    if block:
        yield block


def padded(batch):
    return len(batch) * max(len(r["ids"]) for r in batch)


def snapshots(model, rows, no=NO, yes=YES):
    """Gather four residual-stream sites, keeping only a single vocabulary readout."""
    import torch

    first, pairs = indices(rows)
    device = model.lm_head.weight.device
    length = max(len(r["ids"]) for r in rows)
    # No attention mask needed. All right padding is strictly in the future.
    ids = torch.tensor(
        [r["ids"] + [0] * (length - len(r["ids"])) for r in rows], dtype=torch.long, device=device
    )
    positions = torch.tensor(
        [[len(r["ids"]) - k for k in OFFSETS] + [r["start"] - 1] for r in rows],
        dtype=torch.long,
        device=device,
    )
    batch = torch.arange(len(rows), device=device)
    hidden = []

    def capture(_module, _args, output):
        x = output[0] if isinstance(output, tuple) else output
        hidden.append(x[batch[:, None], positions])

    handles = [layer.register_forward_hook(capture) for layer in model.model.layers]
    try:
        final = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    require(len(hidden) == len(model.model.layers), "Missing layer")
    # Sequence x block x site x channel. Site 0 immediately precedes the answer.
    states = torch.stack(hidden, dim=1)
    logits = model.lm_head(final[batch, positions[:, 0]]).float()
    del final
    hidden.clear()
    restricted = logits[:, [no, yes]]
    total = torch.logsumexp(logits, dim=-1)
    logprob = logits - total[:, None]
    probs = torch.exp(logprob)
    entropy = -(probs * logprob).sum(dim=-1)
    scores = torch.stack(
        (restricted[:, 0], restricted[:, 1], total, entropy, probs.amax(dim=-1)), dim=1
    )
    # The full head above defines the exact final-layer margin.
    readout = model.lm_head.weight[[no, yes]]
    projected = torch.nn.functional.linear(model.model.norm(states[:, :, 0]), readout).float()
    lens = projected[:, :, 1] - projected[:, :, 0]
    lens[:, -1] = restricted[:, 1] - restricted[:, 0]
    if pairs:
        left, right = torch.tensor(pairs, dtype=torch.long, device=device).T
        a, b = states[left].float(), states[right].float()
        rms = (a - b).square().mean(-1).sqrt()
        # More accurate than 1 - cos(a,b) on nearly identical vectors.
        unit = torch.nn.functional.normalize
        delta = unit(a, dim=-1) - unit(b, dim=-1)
        distance = torch.stack((0.5 * delta.square().sum(-1), rms), dim=-1)
    else:
        distance = torch.empty((0, states.shape[1], 4, 2), device=device, dtype=torch.float32)
    middle = len(model.model.layers) // 2 - 1
    raw = states[:, [middle, -1], 0]
    before = states[first, -1, -1]

    def bits(t):
        require(t.dtype == torch.bfloat16, "Unexpected hidden precision")
        return t.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)

    return {
        "hidden": bits(raw),
        "prompt": bits(before),
        "score": scores.cpu().numpy(),
        "lens": lens.cpu().numpy(),
        "distance": distance.cpu().numpy(),
    }


def fixture(model, no=NO, yes=YES):
    """Disjoint artificial token sequences. Includes padding and an altered suffix."""
    import torch

    rows = [
        {"ids": [1, 7, 3, 5, 9, 2, 5, 3, 2, 8], "start": 4},
        {"ids": [1, 7, 3, 5, 9, 2, 5, 3, 4, 6, 7, 9], "start": 4},
    ]
    a, b = snapshots(model, rows, no, yes), snapshots(model, rows, no, yes)
    require(all(np.array_equal(a[k], b[k]) for k in a), "Unstable repeat")
    require(np.all(a["distance"][:, :, -1] == 0), "Future suffix influenced prompt")
    order = snapshots(model, list(reversed(rows)), no, yes)
    require(
        all(np.array_equal(a[k], order[k][::-1]) for k in ("hidden", "score", "lens")),
        "Batch order influenced a query",
    )
    tokens = torch.tensor(
        [rows[0]["ids"] + [0, 0], rows[1]["ids"]], device=model.lm_head.weight.device
    )
    dense = model(input_ids=tokens, use_cache=False, return_dict=True).logits.float()
    check = torch.stack([dense[i, len(r["ids"]) - 1, [no, yes]] for i, r in enumerate(rows)])
    error = float(np.max(np.abs(check.cpu().numpy() - a["score"][:, :2])))
    require(
        np.allclose(check.cpu().numpy(), a["score"][:, :2], atol=0.032, rtol=0.012),
        "Gathered output head differs from dense logits",
    )
    return dict(repeat=True, order=True, causal=True, head_error=error, content=checksum(a))


def checksum(arrays):
    h = hashlib.sha256()
    for k, a in sorted(arrays.items()):
        h.update(encode([k, a.dtype.str, a.shape]))
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def layout(n, g, p, layers=LAYERS, width=WIDTH):
    return {
        "hidden": (np.uint16, (n, 2, width)),
        "prompt": (np.uint16, (g, width)),
        "score": (np.float32, (n, 5)),
        "lens": (np.float32, (n, layers)),
        "distance": (np.float32, (p, layers, 4, 2)),
    }


def validate_arrays(arrays, expected):
    require(arrays.keys() == expected.keys(), "Wrong tensor inventory")
    for name, (dtype, shape) in expected.items():
        a = arrays[name]
        require(a.dtype == dtype and a.shape == shape, "Wrong tensor type or shape")
        ok = np.all((a & 0x7F80) != 0x7F80) if dtype == np.uint16 else np.all(np.isfinite(a))
        require(ok, "Nonfinite values")
    score, d = arrays["score"], arrays["distance"]
    require(np.array_equal(score[:, 1] - score[:, 0], arrays["lens"][:, -1]), "Logit mismatch")
    require(
        np.all(score[:, 2] >= np.amax(score[:, :2], axis=1) - 1e-5)
        and np.all((score[:, 4] > 0) & (score[:, 4] <= 1.00001))
        and np.all((score[:, 3] >= -1e-5) & (score[:, 3] < math.log(VOCAB) + 1e-4)),
        "Invalid output distribution",
    )
    require(np.all(d >= 0) and np.all(d[:, :, :, 0] <= 2.00001), "Invalid pair distances")
    require(np.all(d[:, :, -1, :] == 0), "Causal prompt control failed")


def identity(job, env, i, block):
    rows = [r for batch in block for r in batch]
    first, pairs = indices(rows)
    return dict(
        job=job,
        env=env,
        index=i,
        rows=fingerprint(rows),
        n=len(rows),
        g=len(first),
        p=len(pairs),
        waves=len(block),
        tokens=sum(len(r["ids"]) for r in rows),
        padded=sum(padded(batch) for batch in block),
    )


def archive(arrays, meta, elapsed):
    raw = io.BytesIO()
    header = np.frombuffer(
        encode(dict(meta, elapsed_s=elapsed, content=checksum(arrays))), dtype=np.uint8
    )
    np.savez(raw, header=header, **arrays)
    return raw.getvalue()


def checked(blob, expected, layers=LAYERS, width=WIDTH):
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        header = json.loads(z["header"].tobytes())
        arrays = {k: z[k] for k in z.files if k != "header"}
    extra = {"elapsed_s", "content"}
    require(
        set(header) == expected.keys() | extra
        and all(header[k] == v for k, v in expected.items())
        and math.isfinite(header["elapsed_s"])
        and header["elapsed_s"] > 0,
        "Block does not match this replay",
    )
    require(header["content"] == checksum(arrays), "Broken block checksum")
    validate_arrays(arrays, layout(expected["n"], expected["g"], expected["p"], layers, width))
    return header, arrays


def checkpoint(folder):
    attestation = json.loads((folder / "attestation.json").read_bytes())
    require(fingerprint(attestation) == ATTESTATION, "Wrong checkpoint manifest")
    for key, child in (("inputs", "checkpoint"), ("tokenizer", "tokenizer")):
        for name, expected in attestation[key].items():
            require(
                Path(name).name == name and digest(folder / child / name) == expected,
                "Model file drift",
            )
    return folder / "checkpoint"


def environment():
    import torch

    gpu = torch.cuda.get_device_name()
    require("L40S" in gpu and torch.cuda.is_bf16_supported(), "Unexpected GPU")
    versions = {k: version(k) for k in ("torch", "transformers", "numpy", "safetensors")}
    require(
        versions["torch"].split("+")[0] == "2.14.0" and versions["transformers"] == "5.27.1",
        "Unpinned framework",
    )
    return dict(
        gpu=gpu,
        python=platform.python_version(),
        packages=versions,
        cuda=torch.version.cuda,
        capability=list(torch.cuda.get_device_capability()),
        attention="sdpa",
        dtype="bfloat16",
        revision=REVISION,
        attestation=ATTESTATION,
    )


def load(path):
    import torch
    from transformers import AutoModelForCausalLM

    # The existing serving image does not need Accelerate or automatic dispatch.
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        .eval()
        .to("cuda")
    )
    require(
        model.config.model_type == "qwen3"
        and model.config._attn_implementation == "sdpa"
        and model.lm_head.weight.shape == (VOCAB, WIDTH)
        and len(model.model.layers) == LAYERS
        and all(p.dtype == torch.bfloat16 and p.is_cuda for p in model.parameters()),
        "Wrong architecture or load precision",
    )
    return model


def run(payload, cutoff, commit, cache="/cache", stored="/stored"):
    """Run in the coordinator's air-gapped container with an absolute deadline."""
    tic = time.monotonic()
    require(time.time() + 130 < cutoff, "Late start")
    import torch

    rows = unpack(payload)
    path = checkpoint(Path(cache) / "qwen" / REVISION)
    job = sha(payload)
    out = Path(stored) / "whitebox" / job
    env = environment()
    save(out / "environment.json", encode(env))
    commit()
    notes = dict(
        job=job,
        env=env,
        worker=digest(Path(__file__)),
        plan=PLAN,
        startup_s=time.monotonic() - tic,
        loaded_s=0.0,
        fixture=None,
    )
    chunks = list(blocks(rows))
    blobs, headers, durations = [], [], []
    model = None
    with torch.inference_mode():
        for i, block in enumerate(chunks):
            expected = identity(job, fingerprint(env), i, block)
            file = out / f"block-{i:03}.npz"
            if file.exists():
                blob = file.read_bytes()
                header, _ = checked(blob, expected)
            else:
                if time.time() + max(70, 2 * max(durations, default=0)) > cutoff:
                    break
                if model is None:
                    start = time.monotonic()
                    model = load(path)
                    notes["loaded_s"] = time.monotonic() - start
                    report = fixture(model)
                    save(out / "fixture.json", encode(report))
                    commit()
                if time.time() + max(55, 2 * max(durations, default=0)) > cutoff:
                    break
                start = time.monotonic()
                parts = [snapshots(model, batch) for batch in block]
                arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                blob = archive(arrays, expected, time.monotonic() - start)
                header, _ = checked(blob, expected)
                save(file, blob)
                commit()
                durations.append(time.monotonic() - start)
                print(
                    "Replay",
                    i + 1,
                    len(chunks),
                    header["n"],
                    header["padded"],
                    round(durations[-1], 2),
                    "seconds",
                    flush=True,
                )
            blobs.append(blob)
            headers.append(header)
    if blobs:
        notes["fixture"] = json.loads((out / "fixture.json").read_bytes())
    notes.update(
        complete=len(blobs) == len(chunks),
        blocks=[sha(b) for b in blobs],
        elapsed_s=time.monotonic() - tic,
        finished=datetime.now(UTC).isoformat(),
        gpu_peak=torch.cuda.max_memory_allocated(),
        bytes=sum(map(len, blobs)),
        totals={
            k: sum(h[k] for h in headers)
            for k in ("n", "g", "p", "tokens", "padded", "waves", "elapsed_s")
        },
    )
    save(out / ("run-" + fingerprint(notes) + ".json"), encode(notes))
    commit()
    return notes, blobs
