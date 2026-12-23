"""Verify the saved step-50 fits for assignment-v1 without loading a model."""

import json
import math
import re
from itertools import product
from pathlib import Path

from audit_cue_transfer import read, sha
from audit_replication import ARMS, SEEDS, training_rows

ORIGINAL = Path("artifacts/reviewer/primary-qwen3-8b")
R5 = Path("artifacts/reviewer/qwen3-8b-crossed-22-33")
FREEZE = Path("docs/research/comparison/freeze.json")
REFERENCE = Path("docs/research/replication")
AUDITS = [Path("scripts/audit_replication.py"), Path("scripts/audit_cue_transfer.py")]
SOURCES = [REFERENCE / name for name in ("record.json", "plan.json", "protocol.md")]
SOURCES.extend(AUDITS)
ORIGINAL_ID = "317daaa2a9ac61cbc4f285ecbfb736a84159689815aa9d2f12d05b6abf53c06e"
R5_ID = "e416343e330a2ec632ec81d3bcf3f1f135f95f2bef34317f08a51bf7f6628dc3"
PAIRS = {0: "original", 1: "5101", 2: "5102"}
TRAINING = (
    "model",
    "revision",
    "device",
    "dtype",
    "batch_size",
    "micro_batch",
    "effective_batch",
    "steps",
    "lora",
    "adamw",
    "data_seed",
    "environment",
)


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Changed historical file: {path}")
    return path


def plans():
    # visibility.original() separately verifies the complete original study,
    # frozen comparison contract, runtime and cached base model.
    original = json.loads(checked(ORIGINAL / "record.json", ORIGINAL_ID).read_text())
    primary = original["sha256"]
    plan = json.loads(checked(ORIGINAL / "plan.json", primary["plan.json"]).read_text())
    freeze = json.loads(FREEZE.read_text())
    if plan != freeze["plan"]:
        raise ValueError("Wrong original training plan")

    checked(REFERENCE / "record.json", R5_ID)
    record = json.loads(checked(R5 / "record.json", R5_ID).read_text())["sha256"]
    present = {
        str(p.relative_to(R5))
        for p in R5.rglob("*")
        if p.is_file()
        and p != R5 / "record.json"
        and p.name != ".DS_Store"
        and "__pycache__" not in p.parts
    }
    if present != set(record):
        raise ValueError("Changed historical R5 file set")
    for name, digest in record.items():
        checked(R5 / name, digest)
    for name in ("plan.json", "protocol.md"):
        checked(REFERENCE / name, record[name])
    for path in AUDITS:
        checked(path, record[f"source/{path}"])
    replication = json.loads((R5 / "plan.json").read_text())
    if (
        replication["assignment_seeds"] != {"1": 5101, "2": 5102}
        or replication["seeds"] != list(SEEDS)
        or any(replication[k] != plan[k] for k in TRAINING)
        or any(record[k] != v for k, v in replication["files"].items())
    ):
        raise ValueError("Incompatible R5 plan, environment or inputs")
    return primary, freeze, record, replication


def verify_fit(root, inventory, folder, identity, starts):
    path = folder / "training.json"
    checked(path, inventory[str(path.relative_to(root))])
    meta = json.loads(path.read_text())
    start = meta["initial_sha256"]
    if (
        any(meta[k] != v for k, v in identity.items())
        or meta["performance"]["examples"] != 800
        or len(meta["losses"]) != 50
        or not all(map(math.isfinite, meta["losses"]))
        or not re.fullmatch("[a-f0-9]{64}", start)
        or starts.setdefault(identity["seed"], start) != start
    ):
        raise ValueError(f"Wrong fit identity, trajectory or initialization: {path}")
    final = folder / "final"
    files = {
        name: inventory[str((final / name).relative_to(root))]
        for name in ("adapter_config.json", "adapter_model.safetensors")
    }
    if files != meta["adapters"]["final"]:
        raise ValueError(f"Wrong final checkpoint: {final}")
    for name, digest in files.items():
        checked(final / name, digest)
    config = json.loads((final / "adapter_config.json").read_text())
    # PEFT serialized the same Q/V target set in opposite orders across runs.
    config["target_modules"].sort()
    return config


def fits() -> dict[str, Path]:
    """Keep the protocol's assignment × arm × initialization order before shuffle."""
    primary, freeze, record, replication = plans()
    rows, starts, adapters = [], {}, {}
    reference = None
    for pair, arm in product(PAIRS, ARMS):
        if pair:
            root, inventory = R5, record
            name = f"pair-{pair}/{arm}.jsonl"
            path = root / "inputs" / name
            tokens = replication["encoding_sha256"][name]
        else:
            root, inventory = ORIGINAL, primary
            name = f"train_{arm}.jsonl"
            path = root / "data" / name
            tokens = freeze["checked_tokens"][name]
            checked(path, freeze["plan"]["data_sha256"][name])
        rows.append(read(checked(path, inventory[str(path.relative_to(root))])))
        for seed in SEEDS:
            identity = {
                "arm": arm,
                "seed": seed,
                "plan": inventory["plan.json"],
                "inputs_sha256": tokens,
            }
            if pair:
                identity["pair"] = pair
                folder = root / f"fits/pair-{pair}/seed-{seed}/{arm}/adapter"
            else:
                folder = root / f"adapters/{arm}-{seed}"
            config = verify_fit(root, inventory, folder, identity, starts)
            if reference is not None and config != reference:
                raise ValueError(f"Incompatible adapter configuration: {folder}")
            reference = config
            adapters[f"{PAIRS[pair]}-{arm}-{seed}"] = folder / "final"
    if len(set(starts.values())) != 2:
        raise ValueError("Repeated initialization across seeds")
    # The R5 audit accepts the original study in place of the pilot. Recompute
    # labels and check identical ordered evidence and nested cues in every stratum.
    training_rows(rows)
    return adapters
