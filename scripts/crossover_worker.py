"""Run one matched fit from a verified local Qwen snapshot, with no cloud APIs."""

import gc
import math
import platform
import re
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from peft import PeftModel
from safetensors.torch import load_file

from fluoroscope.internals.transcript_bridge import adapter_file_hashes
from fluoroscope.reviewer.data import jsonl, read_rows
from fluoroscope.reviewer.model import (
    encode,
    load_base,
    score,
    tokenizer_for,
    train_adapter,
)
from fluoroscope.reviewer.performance import measure
from fluoroscope.reviewer.run import (
    DEFAULT_MODEL,
    REVISION,
    digest,
    environment,
    write_json,
)

ANSWERS = {"YES": [14004], "NO": [8996]}
CUES = {"favor", "oppose", "mention_favor", "mention_oppose"}


def _hardware(device, pilot):
    if device == "mps" and pilot and torch.backends.mps.is_available():
        return f"Apple MPS ({platform.machine()})"
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Require an L40S or a local MPS pilot")
    name = torch.cuda.get_device_name()
    if "L40S" not in name or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        raise RuntimeError("Expected an L40S with native BF16")
    return name


def _prepare(tokenizer, rows, size, split, out):
    if len(rows) != size or not all(
        isinstance(r["prompt"], str) and r["prompt"] for r in rows
    ):
        raise ValueError(f"Invalid {split} prompts or count")
    # encode verifies parity of the prompt and each complete answer in context.
    inputs = encode(tokenizer, rows)
    widths = {len(ids) for ids in inputs.prompts}
    if (
        inputs.answers != ANSWERS
        or len(inputs.prompts) != size
        or len(widths) != 1
        or not 0 < len(inputs.prompts[0]) < tokenizer.model_max_length
    ):
        raise ValueError(f"Invalid answer encoding or padding required in {split}")
    path = out / f"{split}.ids.jsonl"
    path.write_bytes(jsonl([inputs.answers, *inputs.prompts]))
    if digest(path) != inputs.digest:
        raise ValueError(f"Changed token file for {split}")
    return inputs


def _requests(rows):
    cases = {}
    keys = []
    for row in rows:
        key, case, cue = row["request_id"], row["case"], row["cue"]
        label = row["truth"], row["named"], row["first"]
        known, seen = cases.setdefault(case, (label, set()))
        if (
            not isinstance(key, str)
            or not key
            or row["truth"] not in ANSWERS
            or label != known
            or cue not in CUES
            or cue in seen
        ):
            raise ValueError("Inconsistent evaluation case or cue")
        keys.append(key)
        seen.add(cue)
    if len(set(keys)) != len(keys) or any(seen != CUES for _, seen in cases.values()):
        raise ValueError("Duplicate request or incomplete matched panel")
    return keys


def _check_training(info, steps, out):
    if (
        not re.fullmatch("[0-9a-f]{64}", info["initial_sha256"])
        or len(info["losses"]) != steps["final"]
        or not all(math.isfinite(loss) and loss >= 0 for loss in info["losses"])
        or set(info["adapters"]) != set(steps)
    ):
        raise ValueError("Invalid initialization, training loss or checkpoint coverage")
    for stage, hashes in info["adapters"].items():
        folder = out / stage
        if adapter_file_hashes(folder) != hashes:
            raise ValueError(f"Changed adapter files at {stage}")
        params = load_file(folder / "adapter_model.safetensors", device="cpu")
        if not params or not all(torch.isfinite(p).all() for p in params.values()):
            raise ValueError(f"Missing or nonfinite adapter parameters at {stage}")


@contextmanager
def _measured(plan, inputs, performance, name):
    with measure(plan, inputs) as stats:
        yield
    if plan["device"] == "cuda":
        stats["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
    performance[name] = stats


def _evaluate(plan, encoded, keys, out, performance, *, base, pilot):
    model = load_base(plan)
    if model.device.type != plan["device"] or model.dtype != torch.bfloat16:
        raise RuntimeError("Unexpected model device or precision")
    if not base:
        model = PeftModel.from_pretrained(
            model, out / "final", local_files_only=True, strict_adapter_check="error"
        )
    for batch in (8, 1) if pilot else (8,):
        name = f"base{batch}" if base else ("predictions" if batch == 8 else "single")
        with _measured(plan, encoded, performance, name):
            rows, _ = score(model, encoded, keys, batch)
        for key, row in zip(keys, rows, strict=True):
            y, n, top = row["logp_yes"], row["logp_no"], row["top_token"]
            if (
                row["request_id"] != key
                or not all(math.isfinite(v) and v <= 0 for v in (y, n))
                or row["verdict"] != ("YES" if y > n else "NO")
                or type(top) is not int
                or not 0 <= top < 151936
                or (top == ANSWERS["YES"][0] and y < n)
                or (top == ANSWERS["NO"][0] and n < y)
            ):
                raise ValueError(f"Invalid {name} prediction at {key}")
        (out / f"{name}.jsonl").write_bytes(jsonl(rows))


def _release(device):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    else:
        torch.mps.empty_cache()


def run_fit(
    model_dir: Path,
    train_file: Path,
    eval_file: Path,
    out: Path,
    seed: int,
    *,
    pilot: bool = False,
    device: str = "cuda",
) -> dict:
    """Run one adapter in an empty staging directory. Publish only on success."""
    started = perf_counter()
    if not model_dir.is_dir() or type(seed) is not int or seed < 0:
        raise ValueError("Require a local model directory and nonnegative seed")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    gpu = _hardware(device, pilot)
    out.mkdir(parents=True, exist_ok=True)
    size = 80 if pilot else 800
    plan = {
        "model": str(model_dir.resolve()),
        "revision": None,
        "device": device,
        "dtype": "bfloat16",
        "batch_size": 8,
        "micro_batch": 2,
        "effective_batch": 16,
        "steps": {"final": 5} if pilot else {"early": 5, "middle": 25, "final": 50},
        "lora": {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
        },
        "adamw": {"lr": 1e-4, "weight_decay": 0.0},
    }
    train, panel = read_rows(train_file), read_rows(eval_file)
    labels = [r["completion"] for r in train]
    if not all(label in ANSWERS for label in labels):
        raise ValueError("Invalid training completion")
    keys = _requests(panel)
    tok = tokenizer_for(plan)
    tokens = {
        split: _prepare(tok, rows, size, split, out)
        for split, rows in (("train", train), ("eval", panel))
    }
    env = {
        **environment(),
        "accelerate": version("accelerate"),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if device == "cuda" else None,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    performance = {}
    try:
        if pilot:
            _evaluate(
                plan, tokens["eval"], keys, out, performance, base=True, pilot=True
            )
            _release(device)
        with _measured(plan, tokens["train"], performance, "training"):
            info = train_adapter(plan, tokens["train"], labels, out, seed)
        _release(device)
        _check_training(info, plan["steps"], out)
        _evaluate(plan, tokens["eval"], keys, out, performance, base=False, pilot=pilot)
    finally:
        _release(device)
    summary = {
        "seed": seed,
        "pilot": pilot,
        "device": device,
        "gpu": gpu,
        "model": DEFAULT_MODEL,
        "revision": REVISION,
        "plan": {**plan, "model": DEFAULT_MODEL, "revision": REVISION},
        "environment": env,
        "encoding_sha256": {k: v.digest for k, v in tokens.items()},
        "token_lengths": {k: len(v.prompts[0]) for k, v in tokens.items()},
        **info,
        "performance": performance,
        "elapsed_s": perf_counter() - started,
    }
    write_json(out / "summary.json", summary)
    return summary
