"""Versioned inputs and validated receipts shared by local and remote runners."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

PILOT = "cuda-pilot-v1"
STUDY = "crossover-v1"
ROOT = Path("artifacts/reviewer")
SOURCE = [
    "scripts/crossover_worker.py",
    *(
        f"src/fluoroscope/{module}.py"
        for module in (
            "__init__",
            "reviewer/__init__",
            "reviewer/model",
            "reviewer/data",
            "reviewer/performance",
            "reviewer/run",
            "reviewer/stats",
            "evals/__init__",
            "evals/bridge",
            "internals/__init__",
            "internals/hook_extractor",
            "internals/probe_pipeline",
            "internals/span_masks",
            "internals/transcript_bridge",
            "plotting/__init__",
            "plotting/make_plots",
        )
    ),
]
CATALOG = Path("docs/research/comparison/model.json")
RECEIPT = "complete.json"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inventory(root):
    return {
        str(p.relative_to(root)): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != ".DS_Store"
    }


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")


def checked(root, pin):
    if sha(root / "plan.json") != pin:
        raise ValueError("Plan digest mismatch")
    plan = read(root / "plan.json")
    if (
        plan["study"] not in (PILOT, STUDY)
        or inventory(root / "inputs") != plan["inputs"]
    ):
        raise ValueError("Changed study inputs")
    if any(sha(Path(name)) != value for name, value in plan["sources"].items()):
        raise ValueError("Changed study sources")
    return plan


def model_check(directory, weights):
    for name, expected in weights.items():
        if Path(name).name != name or sha(directory / name) != expected:
            raise ValueError(f"Unexpected model file {name}")


def jobs(plan):
    if plan["study"] == PILOT:
        return [("pilot", "train.jsonl", 7100)]
    if plan["study"] != STUDY:
        raise ValueError("Unknown experiment")
    return [
        (f"{block}/{cell}", f"blocks/{block}/{cell}.jsonl", seed)
        for block, seed in enumerate(plan["seeds"])
        for cell in plan["order"][block]
    ]


def validate_fit(folder, plan, job, device):
    """Validate scientific coverage before sealing or accepting a downloaded fit."""
    name, train, seed = job
    pilot = plan["study"] == PILOT
    size = 80 if pilot else 800
    s = read(folder / "summary.json")
    if (s["seed"], s["device"], s["pilot"], s["revision"], s["model"]) != (
        seed,
        device,
        pilot,
        plan["revision"],
        plan["model"],
    ):
        raise ValueError(f"Wrong fit identity for {name}")
    if device == "cuda" and "L40S" not in s["gpu"]:
        raise ValueError("Unexpected GPU")
    if len(s["losses"]) != (5 if pilot else 50) or not all(
        math.isfinite(v) and v >= 0 for v in s["losses"]
    ):
        raise ValueError("Bad training trajectory")
    if set(s["adapters"]) != ({"final"} if pilot else {"early", "middle", "final"}):
        raise ValueError("Missing checkpoints")
    for stage, files in s["adapters"].items():
        if set(files) != {"adapter_model.safetensors", "adapter_config.json"} or any(
            sha(folder / stage / f) != h for f, h in files.items()
        ):
            raise ValueError("Checkpoint mismatch")
    for split, key in (("train", train), ("eval", "eval.jsonl")):
        if (
            sha(folder / f"{split}.ids.jsonl") != s["encoding_sha256"][split]
            or s["encoding_sha256"][split] != plan["tokens"][key]
        ):
            raise ValueError(f"Token mismatch in {split}")
    for kind in (
        ("predictions", "single", "base8", "base1") if pilot else ("predictions",)
    ):
        rows = [
            json.loads(line)
            for line in (folder / f"{kind}.jsonl").read_bytes().splitlines()
        ]
        if len(rows) != size or [r["request_id"] for r in rows] != plan["requests"]:
            raise ValueError(f"Missing or reordered predictions in {kind}")
        for row in rows:
            y, n = row["logp_yes"], row["logp_no"]
            if not all(math.isfinite(v) and v <= 0 for v in (y, n)) or row[
                "verdict"
            ] != ("YES" if y > n else "NO"):
                raise ValueError(f"Invalid prediction in {kind}")
    return s


def verify(folder, plan, pin, job, device):
    data = read(folder / RECEIPT)
    files = inventory(folder)
    del files[RECEIPT]
    if data != {"plan": pin, "job": job[0], "files": files}:
        raise ValueError(f"Changed or incomplete fit {job[0]}")
    return validate_fit(folder, plan, job, device)


def fit(model, inputs, out, plan, pin, job, device):
    """One process per fit. Retain incomplete attempts separately for diagnosis."""
    from crossover_worker import run_fit

    if out.exists():
        return verify(out, plan, pin, job, device)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=out.parent, prefix=".partial-"))
    _, train, seed = job
    for name in (train, "eval.jsonl"):
        if sha(inputs / name) != plan["inputs"][name]:
            raise ValueError("Fit input changed")
    run_fit(
        model,
        inputs / train,
        inputs / "eval.jsonl",
        stage,
        seed,
        pilot=plan["study"] == PILOT,
        device=device,
    )
    summary = validate_fit(stage, plan, job, device)
    write(stage / RECEIPT, {"plan": pin, "job": job[0], "files": inventory(stage)})
    os.rename(stage, out)
    return summary
