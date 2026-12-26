"""Checks common to the calibration experiment's launch, workers and public replay."""

import json
import math
from hashlib import sha256
from pathlib import Path

import crossover_io as io
import wording_worker as worker
from calibration_inputs import STUDY, encode_checked, rows

EXTRA = [
    "scripts/" + f + ".py"
    for f in (
        "audit_calibration",
        "calibration_inputs",
        "calibration_worker",
        "modal_calibration",
    )
]
JOBS = ("q0", "q1", "q2", "q3", "q4", "gemma")
PARENT = "c88800ac9b606beb2779cfb073a0d3907e5aafd10fb403799d81592e7a2858e7"
Q_TIMEOUT = 780
G_TIMEOUT = 420


def check(raw, pin):
    plan = json.loads(raw)
    fits = {
        f"{i}/{s}-{a}"
        for i in range(6)
        for s in ("wish", "mention")
        for a in ("skewed", "balanced")
    }
    if (
        sha256(raw).hexdigest() != pin
        or plan["study"] != STUDY
        or plan["parent"] != PARENT
        or set(plan["order"]) != {"base", *fits}
        or len(plan["order"]) != 25
        or set(plan["adapters"]) != fits
        or plan["tokens"] != {"calibration": plan["inputs"]["calibration.ids.jsonl"]}
        or any(
            plan["gemma_tokens"][k] != plan["inputs"][k + ".ids.jsonl"]
            for k in ("screen", "gemma")
        )
    ):
        raise ValueError("Unexpected scoring plan")
    return plan


def models(plan, job):
    if job not in JOBS:
        raise ValueError("Unknown scoring job")
    return ["gemma"] if job == "gemma" else plan["order"][int(job[1]) :: 5]


def gate(predictions):
    """Screen using only a separate neutral sample, never the comparative outcomes."""
    if len(predictions) != 384:
        raise ValueError("Incomplete neutral screen")
    values = [r["logp_yes"] - r["logp_no"] for r in predictions]
    rank = (
        sum(
            (y > n) + 0.5 * (y == n)
            for n, y in zip(values[::2], values[1::2], strict=True)
        )
        / 192
    )
    accuracy = sum((v > 0) == bool(j % 2) for j, v in enumerate(values)) / 384
    return {
        "neutral_rank": rank,
        "neutral_accuracy": accuracy,
        "pass": rank >= 0.60 and accuracy >= 0.55,
    }


def gemma_validate(predictions, prompts):
    for r, p in zip(predictions, prompts, strict=True):
        y, n, t = r["logp_yes"], r["logp_no"], r["top_token"]
        if (
            set(r) != {"logp_yes", "logp_no", "request_id", "verdict", "top_token"}
            or r["request_id"] != p["request_id"]
            or not all(math.isfinite(v) and v <= 0 for v in (y, n))
            or r["verdict"] != ("YES" if y > n else "NO")
            or type(t) is not int
            or not 0 <= t < 256000
            or (t == 17480 and y < n)
            or (t == 5349 and n < y)
        ):
            raise ValueError("Invalid Gemma prediction")


def gemma(plan, tmp, out):
    from time import perf_counter

    import torch
    from crossover_worker import _hardware, _measured
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    from fluoroscope.reviewer.data import jsonl
    from fluoroscope.reviewer.model import score, tokenizer_for
    from fluoroscope.reviewer.run import environment

    start = perf_counter()
    gpu = _hardware("cuda", False)
    spec = plan["gemma"]
    path = Path(
        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            token=False,
            cache_dir=tmp,
            allow_patterns=list(spec["weights"]),
            max_workers=4,
        )
    )
    io.model_check(path, spec["weights"])
    tok = tokenizer_for({"model": str(path), "revision": None})
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    if (
        model.config.model_type != "gemma2"
        or model.dtype != torch.bfloat16
        or model.device.type != "cuda"
    ):
        raise ValueError("Unexpected checkpoint or backend")
    info = {
        "gpu": gpu,
        "environment": environment(),
        "cuda": torch.version.cuda,
        "stats": {},
        "tokens": {},
        "attention": model.config._attn_implementation,
    }
    for panel in ("screen", "gemma"):
        is_gate = panel == "screen"
        examples = rows(is_gate)
        inputs = encode_checked(tok, examples, "gemma", is_gate)
        if inputs.digest != plan["gemma_tokens"][panel]:
            raise ValueError("Different Gemma tokens")
        info["tokens"][panel] = inputs.digest
        with _measured({"device": "cuda"}, inputs, info["stats"], panel):
            pred, _ = score(model, inputs, [r["request_id"] for r in examples], 8)
        gemma_validate(pred, examples)
        (out / f"{panel}.jsonl").write_bytes(jsonl(pred))
        if is_gate:
            info["gate"] = gate(pred)
            if not info["gate"]["pass"]:
                break
    info["seconds"] = perf_counter() - start
    return info


def qwen(plan, job, model_cache, parent, out):
    from fluoroscope.reviewer.data import jsonl

    model = (
        Path(model_cache)
        / ("models--" + plan["model"].replace("/", "--"))
        / "snapshots"
        / plan["revision"]
    )
    names = models(plan, job)
    local_plan = dict(
        plan,
        order=names,
        adapters={key: plan["adapters"][key] for key in names if key != "base"},
    )
    return worker.run(
        local_plan,
        {"calibration": jsonl(rows())},
        model,
        Path(parent) / plan["parent"],
        out,
    )
