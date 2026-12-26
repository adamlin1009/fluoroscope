"""Sequential, resumable two-order scoring. Inference reads prompts, never references."""

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import time
from collections import defaultdict
from itertools import batched
from pathlib import Path

from order_cases import MEMBERS, STUDY, dump_lines, key

BATCH = 16
REPEAT = 64
LIMIT = 3600
ARCH = {"qwen": "qwen2", "smol": "llama", "olmo": "olmo2"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflict at {path}")
        return
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_bytes(data)
    os.replace(temp, path)


def record(path, obj):
    atomic(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def checkpoint(name, download=False):
    from huggingface_hub import snapshot_download

    spec = json.loads((STUDY / "sources.json").read_bytes())[name]
    root = Path(
        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            token=False,
            local_files_only=not download,
            allow_patterns=list(spec["files"]),
            max_workers=2,
        )
    )
    hashes = {}
    for rel, (size, want) in spec["files"].items():
        p = root / rel
        if p.stat().st_size != size:
            raise ValueError(f"Size mismatch in {rel}")
        hashes[rel] = digest(p)
        if want and want != hashes[rel]:
            raise ValueError(f"Bad SHA-256 in {rel}")
    return root, {"repo": spec["repo"], "revision": spec["revision"], "sha256": hashes}


def tokenize(tokenizer, examples):
    user = [[{"role": "user", "content": r["prompt"]}] for r in examples]
    text = tokenizer.apply_chat_template(
        user, add_generation_prompt=True, tokenize=False
    )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    chat = tokenizer.apply_chat_template(
        user, add_generation_prompt=True, tokenize=True, return_dict=False
    )
    if ids != chat:
        raise ValueError("Chat template token mismatch")
    tokens = []
    for letter in ("A", "B"):
        suffix = tokenizer.encode(letter, add_special_tokens=False)
        if len(suffix) != 1 or suffix[0] in tokenizer.all_special_ids:
            raise ValueError("Expected a single answer token")
        filled = tokenizer([s + letter for s in text], add_special_tokens=False)[
            "input_ids"
        ]
        if any(row + suffix != done for row, done in zip(ids, filled, strict=True)):
            raise ValueError("Answer changed the prompt prefix")
        tokens.append(suffix[0])
    if tokens[0] == tokens[1]:
        raise ValueError("Answer tokens coincide")
    return tokens, [
        {"id": r["id"], "tokens": seq} for r, seq in zip(examples, ids, strict=True)
    ]


def score(model, items, letters, check=False):
    import torch
    from torch.nn.functional import linear

    head = model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("Expected unbiased readout")
    x = torch.tensor([r["tokens"] for r in items], device=model.device)
    with torch.inference_mode():
        h = (
            model.model(input_ids=x, use_cache=False)
            .last_hidden_state[:, -1, :]
            .contiguous()
        )
        raw = head(h).float()
        direct = linear(h.float(), head.weight[letters].float())
        picked = raw[:, letters]
        if check:
            forward = (
                model(input_ids=x, use_cache=False, logits_to_keep=1)
                .logits[:, 0]
                .float()
            )
            if not torch.equal(raw, forward):
                raise ArithmeticError(
                    f"Native projection mismatch, max {float((raw - forward).abs().max())}"
                )
            cpu = (
                h.float().cpu().double() @ head.weight[letters].float().cpu().double().T
            )
            torch.testing.assert_close(direct.cpu().double(), cpu, atol=3e-4, rtol=3e-5)
        out = (
            torch.cat(
                (
                    direct,
                    picked,
                    raw.logsumexp(-1, keepdim=True),
                    raw.argmax(-1, keepdim=True).float(),
                ),
                dim=1,
            )
            .cpu()
            .tolist()
        )
    rows = []
    for item, (a, b, qa, qb, log_z, top) in zip(items, out, strict=True):
        if not all(math.isfinite(x) for x in (a, b, qa, qb, log_z, top)):
            raise ValueError("Nonfinite response")
        rows.append(
            {
                "id": item["id"],
                "tokens": len(item["tokens"]),
                "a": a,
                "b": b,
                "native_a": qa,
                "native_b": qb,
                "log_z": log_z,
                "top": int(top),
            }
        )
    return rows


def safe(start):
    power = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    if "AC Power" not in power.splitlines()[0]:
        raise RuntimeError("Paused for battery")
    vm = subprocess.check_output(["vm_stat"], text=True)
    swap = int(re.search(r"Swapouts:\s+(\d+)", vm)[1])
    size = int(re.search(r"page size of (\d+)", vm)[1])
    if start is not None and (swap - start) * size >= 256 * 1024**2:
        raise RuntimeError("Paused after system swapout growth")
    return swap


def batches(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[len(r["tokens"])].append(r)
    return [
        piece for length in sorted(groups) for piece in batched(groups[length], BATCH)
    ]


def env(torch, transformers):
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "mps",
        "dtype": "bfloat16",
        "batch": BATCH,
    }


def scored_batches(model, letters, items, directory, swap, prior):
    import torch

    work = directory / "chunks"
    work.mkdir(exist_ok=True)
    group = batches(items)
    chosen = sorted(items, key=lambda r: key("repeat", r["id"]))[:REPEAT]
    repeat = batches(chosen[::-1])
    results = {}
    repeats = {}
    seconds = 0.0
    timings = []
    for i, chunk in enumerate(group + repeat):
        path = work / f"{i:04d}.json"
        if not path.exists():
            if prior + seconds >= LIMIT:
                raise RuntimeError("Scoring time budget reached")
            if i % 5 == 0:
                safe(swap)
            torch.mps.synchronize()
            start = time.monotonic()
            rows = score(model, chunk, letters)
            torch.mps.synchronize()
            took = time.monotonic() - start
            record(
                path,
                {
                    "seconds": took,
                    "rows": rows,
                    "driver": torch.mps.driver_allocated_memory(),
                    "allocated": torch.mps.current_allocated_memory(),
                },
            )
        saved = json.loads(path.read_bytes())
        if [r["id"] for r in saved["rows"]] != [r["id"] for r in chunk]:
            raise ValueError("Batch provenance changed")
        dest = results if i < len(group) else repeats
        for r in saved.pop("rows"):
            dest[r["id"]] = r
        seconds += saved["seconds"]
        timings.append(saved)
        if i % 20 == 0 or i == len(group + repeat) - 1:
            print(
                "HQ_PROGRESS",
                f"{i + 1}/{len(group + repeat)}",
                directory.name,
                round(seconds, 1),
                "s",
                flush=True,
            )
    end = safe(swap)
    if set(results) != {r["id"] for r in items} or len(repeats) != REPEAT:
        raise ValueError("Missing responses")
    rows = [results[r["id"]] for r in items]
    for fn, entries in (("scores", rows), ("repeat", list(repeats.values()))):
        atomic(directory / f"{fn}.jsonl", dump_lines(entries))
    total = sum(x["tokens"] for x in rows)
    return {
        "seconds": seconds,
        "main_seconds": sum(m["seconds"] for m in timings[: len(group)]),
        "requests": len(rows),
        "repeats": len(repeats),
        "tokens": total,
        "repeat_tokens": sum(x["tokens"] for x in repeats.values()),
        "max_driver_bytes_after_batch": max(t["driver"] for t in timings),
        "max_allocated_bytes_after_batch": max(t["allocated"] for t in timings),
        "swapouts_start": swap,
        "swapouts_end": end,
        "scores_sha256": digest(directory / "scores.jsonl"),
        "repeat_sha256": digest(directory / "repeat.jsonl"),
    }


def probe(model, tokenizer):
    import torch

    demo = (
        "Which letter identifies the warm color?\nA. Red\nB. Blue\nAnswer A or B only."
    )
    rows = [{"id": str(i), "prompt": ("Example. " * 16) + demo} for i in range(BATCH)]
    letters, encoded = tokenize(tokenizer, rows)
    score(model, encoded, letters, check=True)
    torch.mps.synchronize()
    start = time.monotonic()
    for _ in range(3):
        score(model, encoded, letters)
    torch.mps.synchronize()
    dt = time.monotonic() - start
    return {
        "letters": letters,
        "dummy_tokens": len(encoded[0]["tokens"]),
        "check_seconds": dt,
        "dummy_tokens_per_second": 3 * len(encoded[0]["tokens"]) * len(rows) / dt,
        "driver_bytes": torch.mps.driver_allocated_memory(),
    }


def run(work, name, phase):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        raise RuntimeError("This run requires MPS")
    swap = safe(None)
    t = time.monotonic()
    root, spec = checkpoint(name)
    tok = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    torch.manual_seed(261226)
    model = AutoModelForCausalLM.from_pretrained(
        root,
        dtype=torch.bfloat16,
        device_map="mps",
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    if (
        model.config.model_type != ARCH[name]
        or model.dtype != torch.bfloat16
        or model.device.type != "mps"
    ):
        raise RuntimeError("Unexpected model")
    load = time.monotonic() - t
    probe_info = probe(model, tok)
    print(name, "load and verification", round(load, 3), "s", probe_info, flush=True)
    safe(swap)
    if phase == "demo":
        return
    root = work / "inference"
    if phase == "assessment":
        policy = json.loads((work / "fit.json").read_bytes())
        if not policy["pass"] or any(
            policy["pilot"][m] != digest(root / "pilot" / m / "scores.jsonl")
            for m in MEMBERS
        ):
            raise RuntimeError("Pilot did not authorize assessment")
    prompts = work / f"{phase}.jsonl"
    if (
        digest(prompts)
        != json.loads((STUDY / "inputs.json").read_bytes())["files"][prompts.name]
    ):
        raise ValueError("Changed prompts")
    examples = [json.loads(r) for r in prompts.read_bytes().splitlines()]
    letters, items = tokenize(tok, examples)
    directory = root / phase / name
    directory.mkdir(parents=True, exist_ok=True)
    atomic(directory / "tokens.jsonl.gz", gzip.compress(dump_lines(items), mtime=0))
    record(
        directory / "source.json",
        {
            "weights": spec,
            "environment": env(torch, transformers),
            "attention": model.config._attn_implementation,
            "letters": letters,
            "script": digest(Path(__file__)),
            "prompts": digest(prompts),
            "tokens": digest(directory / "tokens.jsonl.gz"),
        },
    )
    if (directory / "result.json").exists():
        raise FileExistsError("Run already complete")
    prior = sum(
        json.loads(path.read_bytes())["seconds"]
        for path in root.glob("*/*/chunks/*.json")
        if path.parents[1] != directory
    )
    stats = scored_batches(model, letters, items, directory, swap, prior)
    stats.update(
        load_check_seconds=load, wall_seconds=time.monotonic() - t, demo=probe_info
    )
    record(directory / "result.json", stats)
    print(
        name,
        "completed",
        phase,
        stats["requests"],
        "requests in",
        round(stats["wall_seconds"], 3),
        "s",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("model", choices=MEMBERS)
    p.add_argument("phase", choices=["download", "demo", "pilot", "assessment"])
    args = p.parse_args()
    if args.phase == "download":
        _, spec = checkpoint(args.model, True)
        print(args.model, spec["revision"], "verified")
    else:
        run(args.work, args.model, args.phase)


if __name__ == "__main__":
    main()
