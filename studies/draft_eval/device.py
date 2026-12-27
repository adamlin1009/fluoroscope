"""Pinned single-model CUDA runner. Offline, restartable and label-free."""

import gzip
import math
import os
import platform
import time
from importlib.metadata import distributions
from pathlib import Path
import json

from common import encode, now, digest, sha, json_read
from wire import require, verify_wire, batches, same_tokens, execute, END, fingerprint

GPU = "L40S"


def environment():
    import torch
    import subprocess

    packages = {d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]}
    gpu = torch.cuda.get_device_name()
    require(GPU in gpu and torch.cuda.is_bf16_supported(), "Wrong GPU or dtype unsupported")
    return dict(
        gpu=gpu,
        python=platform.python_version(),
        cuda=torch.version.cuda,
        capability=list(torch.cuda.get_device_capability()),
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        packages=packages,
        settings={
            k: os.environ.get(k)
            for k in ("VLLM_BATCH_INVARIANT", "VLLM_ENABLE_V1_MULTIPROCESSING", "OMP_NUM_THREADS")
        },
    )


class Backend:
    def __init__(self, model, path, cutoff):
        from vllm import LLM, SamplingParams

        self.model = model
        self.cutoff = cutoff
        self.params = SamplingParams
        self.llm = LLM(
            model=str(path),
            dtype="bfloat16",
            quantization=None,
            trust_remote_code=False,
            generation_config="vllm",
            skip_tokenizer_init=True,
            seed=20261226,
            tensor_parallel_size=1,
            enable_prefix_caching=True,
            enforce_eager=True,
            max_model_len=4096 if model == "gemma" else 8192,
            max_num_seqs=128,
            max_num_batched_tokens=8192,
            gpu_memory_utilization=0.87,
            disable_log_stats=False,
            logits_processors=["cuda_nucleus:PilotNucleus"] if model == "qwen" else None,
        )

    def generate(self, requests):
        require(time.time() + 25 < self.cutoff, "Compute window closing")
        require(len({q["sample"] for q in requests}) == 1, "Mixed sampling wave")
        params = [
            self.params(
                n=1,
                max_tokens=80,
                seed=q["seed"],
                temperature=0.8 if q["sample"] else 0.0,
                top_p=1.0,
                top_k=-1,
                min_p=0.0,
                repetition_penalty=1.0,
                detokenize=False,
                stop_token_ids=END[self.model].copy(),
            )
            for q in requests
        ]
        require(
            all(
                p.seed == q["seed"]
                and p.max_tokens == 80
                and p.top_p == 1.0
                and p.temperature == (0.8 if q["sample"] else 0.0)
                for q, p in zip(requests, params, strict=True)
            ),
            "Effective sampling changed",
        )
        if requests[0]["sample"]:
            import cuda_nucleus

            before = cuda_nucleus.PilotNucleus.applied
        inputs = [{"prompt_token_ids": q["ids"]} for q in requests]
        t = time.monotonic()
        results = self.llm.generate(inputs, sampling_params=params, use_tqdm=False)
        elapsed = time.monotonic() - t
        if requests[0]["sample"]:
            require(cuda_nucleus.PilotNucleus.applied > before, "Custom sampling step not executed")
        out = []
        for q, result in zip(requests, results, strict=True):
            require(
                list(result.prompt_token_ids) == q["ids"]
                and result.finished
                and len(result.outputs) == 1,
                "Input or return shape drift",
            )
            seq = result.outputs[0]
            require(seq.finish_reason in ("stop", "length"), "Nonstandard finish reason")
            stats = result.metrics
            if stats is not None and getattr(stats, "is_corrupted", False):
                raise ValueError("Corrupt request")
            service = None
            if stats is not None and stats.scheduled_ts > 0:
                service = stats.last_token_ts - stats.scheduled_ts
            measured = service is not None and math.isfinite(service) and service > 0
            out.append(
                (
                    list(seq.token_ids),
                    dict(
                        seconds=service if measured else elapsed,
                        clock="service" if measured else "wave",
                        cached=result.num_cached_tokens or 0,
                    ),
                )
            )
        return out, dict(seconds=elapsed, count=len(requests))


def checked_block(blob, job_id, index, inputs):
    pack = json.loads(gzip.decompress(blob))
    require(
        set(pack) == {"hash", "body"} and fingerprint(pack["body"]) == pack["hash"], "Corrupt block"
    )
    data = pack["body"]
    require(
        data["job"] == job_id and data["index"] == index and data["inputs"] == fingerprint(inputs),
        "Block does not belong to this request",
    )
    require([r["id"] for r in data["entries"]] == [r["id"] for r in inputs], "Block order")
    require(bool(data["repeat"]) == (index == 0), "Missing or unexpected sentinel repeat")
    if index == 0:
        require(same_tokens(data["entries"]) == same_tokens(data["repeat"]), "Repeat mismatch")
    return data


def block_bytes(data):
    return gzip.compress(
        encode({"hash": fingerprint(data), "body": data}).encode(), compresslevel=3, mtime=0
    )


def save_once(path, blob):
    if path.exists():
        require(path.read_bytes() == blob, "Refuse to change an existing artifact")
        return
    tmp = path.with_name("." + path.name + f"-{time.time_ns()}.tmp")
    with tmp.open("xb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    require(not path.exists(), "Competing write")
    tmp.rename(path)


def checkpointed(job, rows, out, make, commit, cutoff):
    """Durable independent chunks, marked after the identical rank-zero repeat."""
    job_id = fingerprint(job)
    model = job["model"]
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.glob("repeat-failure-*.json.gz")), "Existing failed repeat blocks recovery")
    blocks = []
    engine = None
    durations = []
    for index, chunk in enumerate(batches(rows)):
        file = out / f"block-{index:03}.json.gz"
        if file.exists():
            blob = file.read_bytes()
            checked_block(blob, job_id, index, chunk)
            blocks.append(blob)
            continue
        if time.time() + max(65.0, 2 * max(durations, default=0)) > cutoff:
            break
        if engine is None:
            engine, tok = make()
        start = time.monotonic()
        entries, waves = execute(chunk, model, tok, engine)
        again, second = [], []
        if index == 0:
            engine.llm.reset_prefix_cache()
            again, second = execute(chunk, model, tok, engine)
        data = dict(
            job=job_id,
            index=index,
            inputs=fingerprint(chunk),
            entries=entries,
            waves=waves,
            repeat=again,
            repeat_waves=second,
            finished=now(),
            elapsed_s=time.monotonic() - start,
        )
        blob = block_bytes(data)
        if index == 0 and same_tokens(entries) != same_tokens(again):
            save_once(out / ("repeat-failure-" + sha(blob) + ".json.gz"), blob)
            commit()
            raise RuntimeError("Failed same-token repeat")
        checked_block(blob, job_id, index, chunk)
        save_once(file, blob)
        commit()
        blocks.append(blob)
        durations.append(time.monotonic() - start)
        print(model, index, len(chunk), round(durations[-1], 2), "seconds", flush=True)
    return blocks


def run(payload, cutoff, commit):
    tic = time.monotonic()
    require(time.time() + 130 < cutoff, "Late start")
    decoded = json.loads(gzip.decompress(payload))
    require(set(decoded) == {"job", "inputs"}, "Bad payload schema")
    job, rows = decoded["job"], decoded["inputs"]
    require(fingerprint(rows) == job["input_hash"], "Payload digest")
    model, part = job["model"], job["part"]
    verify_wire(rows, part, model)
    spec = job["spec"]
    for name, expected in job["software"].items():
        root = Path("/root") if name == "platform_jobs.py" else Path("/root/worker")
        require(Path(name).name == name and digest(root / name) == expected, "Worker changed")
    folder = Path("/cache") / model / spec["revision"]
    require(
        json_read(folder / "attestation.json") == spec and spec["stop"] == END[model],
        "Cache identity",
    )
    for group, key in [("tokenizer", "tokenizer"), ("inputs", "checkpoint")]:
        for name, expected in spec[group].items():
            require(
                Path(name).name == name and digest(folder / key / name) == expected, "File digest"
            )
    env = environment()
    if part == "evaluation":
        require(fingerprint(env) == job["environment"], "Changed CUDA environment")
    out = Path("/stored") / part / fingerprint(job)
    out.mkdir(parents=True, exist_ok=True)
    # Commit the environment before any checkpoint can be reused. A preempted
    # VM may not mix different workers or dependency sets in its continuation.
    save_once(out / "environment.json", encode(env).encode())
    commit()
    notes = dict(startup_s=time.monotonic() - tic, env=env, loaded_s=0.0)

    def make():
        from transformers import AutoTokenizer

        t = time.monotonic()
        tok = AutoTokenizer.from_pretrained(
            folder / "tokenizer", local_files_only=True, trust_remote_code=False
        )
        backend = Backend(model, folder / "checkpoint", cutoff)
        notes["loaded_s"] = time.monotonic() - t
        return backend, tok

    blocks = checkpointed(job, rows, out, make, commit, cutoff)
    import torch

    notes.update(
        elapsed_s=time.monotonic() - tic,
        finished=now(),
        gpu_peak=torch.cuda.max_memory_allocated(),
        complete=len(blocks) == len(list(batches(rows))),
        blocks=[sha(b) for b in blocks],
    )
    save_once(out / ("run-" + fingerprint(notes) + ".json"), encode(notes).encode())
    commit()
    return notes, blocks
