"""Read-only R5 closeout. Check source, plan, saved fits and raw prediction links."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from audit_replication import audit


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_fields(path, expected):
    data = json.loads(path.read_text())
    for name, value in expected.items():
        if data.get(name) != value:
            raise ValueError(f"Wrong {name} in {path}")
    return data


def verify_fit(root, job, frozen, tokens):
    pair, seed, arm = job
    base = root / f"fits/pair-{pair}/seed-{seed}/{arm}"
    identity = {
        "pair": pair,
        "seed": seed,
        "arm": arm,
        "plan": frozen,
        "inputs_sha256": tokens[f"pair-{pair}/{arm}.jsonl"],
    }
    fit = check_fields(base / "adapter/training.json", identity)
    if len(fit["losses"]) != 50 or not all(map(math.isfinite, fit["losses"])):
        raise ValueError(f"Invalid training trajectory for {job}")
    for stage in ("early", "middle", "final"):
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            path = base / "adapter" / stage / name
            if sha(path) != fit["adapters"][stage][name]:
                raise ValueError(f"Checkpoint changed at {path}")
    for variant in ("win", "lose"):
        check_fields(
            base / variant / "summary.json",
            {
                **identity,
                "variant": variant,
                "adapter_sha256": fit["adapters"]["final"],
                "dev_sha256": tokens[f"{variant}.jsonl"],
                "predictions_sha256": sha(base / variant / "predictions.jsonl"),
            },
        )


def verify(root, reference, pilot):
    frozen = sha(reference)
    if sha(root / "plan.json") != frozen:
        raise ValueError("Run differs from reference plan")
    plan = check_fields(
        reference,
        {"study": "R5", "split": "dev", "parent_record": sha(pilot / "record.json")},
    )
    record = json.loads((root / "record.json").read_text())["sha256"]
    actual = {
        str(p.relative_to(root)): sha(p)
        for p in root.rglob("*")
        if p.is_file()
        and p != root / "record.json"
        and p.name != ".DS_Store"
        and "__pycache__" not in p.parts
    }
    if actual != record or any(
        actual.get(path) != checksum for path, checksum in plan["files"].items()
    ):
        raise ValueError("Inventory or frozen file differs")
    for job in plan["order"]:
        verify_fit(root, job, frozen, plan["encoding_sha256"])
    independent = audit(pilot, root)
    with (root / "analysis/effects.csv").open(newline="") as f:
        cells = [
            r
            for r in csv.DictReader(f)
            if r["scope"] == "cell" and r["variant"] in ("win", "lose")
        ]
    reported = {
        (int(r["pair"]), int(r["seed"]), r["variant"], r["truth"]): r for r in cells
    }
    if len(cells) != 16 or len(reported) != 16:
        raise ValueError("Incomplete comparison")
    for pair, seed, variant, truth, nats, pp in independent:
        cell = reported[pair, seed, variant, truth]
        for name, value in (("margin_nats", nats), ("effect_pp", pp)):
            if not math.isclose(float(cell[name]), value, rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Audit disagreement on {name} for {cell}")
    return {
        "plan_sha256": frozen,
        "record_sha256": sha(root / "record.json"),
        "files": len(actual),
        "fits": len(plan["order"]),
        "independent_cells": len(independent),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--reference", type=Path, default=Path("docs/research/replication/plan.json")
    )
    parser.add_argument(
        "--pilot", type=Path, default=Path("artifacts/reviewer/qwen3-8b-difficulty-11")
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.reference, args.pilot), indent=2))
