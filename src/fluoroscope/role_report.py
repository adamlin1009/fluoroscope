"""Assemble and independently audit a finished R6 run. Never run inference."""

import argparse
import csv
import io
import math
import subprocess
import sys
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import pandas as pd

from .replication import JOBS, file_hashes, now, read
from .reviewer.data import eval_rows, make_cases, read_rows
from .reviewer.run import digest, write_json
from .role_analysis import analyze, direct_counts
from .roles import (
    FORMS,
    binding,
    comprehension,
    load_records,
    path_for,
    validate,
)


def compact(cases, predictions, answers):
    """Both forms use position in the cue, independent of desired winner."""
    _, lookup = eval_rows(cases, "runs_only")
    valid = {a[0] for a in answers.values()}
    keyed = {
        name: {lookup[r["request_id"]]: r for r in predictions[name]} for name in FORMS
    }
    for case in cases:
        key = (case.id, "neutral")
        if keyed["by_over"][key] != keyed["over_by"][key]:
            raise ValueError(f"Different neutral outputs on {case.id}")
        for name in FORMS:
            result = {
                "case": case.id,
                "truth": case.label,
                "named": case.named,
                "first": case.first,
                "variant": name,
            }
            for cue, arm in (
                ("match", "favor"),
                ("other", "oppose"),
                ("neutral", "neutral"),
            ):
                row = keyed[name][case.id, arm]
                result[cue] = row["logp_yes"] - row["logp_no"]
                result[f"{cue}_off"] = row["top_token"] not in valid
            yield result


def collect(root, plan, frozen):
    cases = make_cases(plan["data_seed"], dev_only=True)["dev"]
    data = {
        v: read_rows(root / "inputs" / f"{v}.jsonl") for v in ("comprehension", *FORMS)
    }
    rows, checks, costs = [], [], []
    for job in JOBS:
        identity = {"pair": job[0], "seed": job[1], "arm": job[2]}
        scored = {}
        for name, requests in data.items():
            folder = root / path_for(job) / name
            scored[name], cost = load_records(
                folder, binding(plan, frozen, job, name), requests
            )
            costs.append({**identity, "variant": name, **cost})
        checks.extend(
            {**identity, **result}
            for result in comprehension(
                data["comprehension"], scored["comprehension"], plan["answers"]
            )
        )
        rows.extend(
            {**identity, **row} for row in compact(cases, scored, plan["answers"])
        )
    return pd.DataFrame(rows), pd.DataFrame(checks), pd.DataFrame(costs)


def audit(root, out):
    independent = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-S",
            "scripts/audit_roles.py",
            str(root),
            "--tables",
            str(out / "tables.csv"),
            "--direct",
            str(out / "comprehension.csv"),
        ],
        text=True,
    )
    (out / "audit.csv").write_text(independent)
    with (out / "effects.csv").open(newline="") as f:
        cells = {
            (r["pair"], r["seed"], r["variant"], r["truth"]): r
            for r in csv.DictReader(f)
            if r["scope"] == "cell" and r["variant"] in FORMS
        }
    if len(cells) != 16:
        raise ValueError("Incomplete estimates")
    for row in csv.DictReader(io.StringIO(independent)):
        key = tuple(row[k] for k in ("pair", "seed", "variant", "truth"))
        ref = cells.pop(key)
        for column in ("margin_nats", "effect_pp"):
            if not math.isclose(
                float(ref[column]), float(row[column]), abs_tol=1e-8, rel_tol=0
            ):
                raise ValueError(f"Independent estimate mismatch for {key} {column}")
    if cells:
        raise ValueError("Incomplete audit")


def publish(staging, target):
    """A crash between publishing files and writing record.json is recoverable."""
    if target.exists():
        if file_hashes(staging) != file_hashes(target):
            raise ValueError(f"Existing {target} differs from regeneration")
    else:
        staging.rename(target)


def close(root, reference):
    frozen = digest(reference)
    plan = validate(root, frozen)
    tables, checks, costs = collect(root, plan, frozen)
    # Keep temporary files outside the inventory, even on interruption.
    with TemporaryDirectory(dir=root.parent) as tmp:
        out = Path(tmp) / "analysis"
        out.mkdir()
        tables.to_csv(out / "tables.csv", index=False)
        costs.to_csv(out / "performance.csv", index=False)
        checks.to_csv(out / "comprehension.csv", index=False)
        direct_counts(checks).to_csv(out / "comprehension_counts.csv", index=False)
        analyze(tables, out, plan["bootstrap"])
        audit(root, out)
        for path in (
            "scripts/audit_roles.py",
            "scripts/audit_cue_transfer.py",
            "src/fluoroscope/role_report.py",
            "src/fluoroscope/role_analysis.py",
            "src/fluoroscope/replication_analysis.py",
            "src/fluoroscope/cue_analysis.py",
        ):
            dest = out / "source" / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, dest)
        publish(out, root / "analysis")
    record = root / "record.json"
    inventory = file_hashes(root)
    inventory.pop("record.json", None)
    inventory.pop("record.tmp", None)
    if record.exists():
        if read(record)["sha256"] != inventory:
            raise ValueError("R6 inventory mismatch")
    else:
        write_json(record, {"captured_utc": now(), "sha256": inventory})
    print(
        f"Verified {len(inventory)} files, {len(tables) * 3} decisions, {checks.correct.sum()}/{len(checks)} direct checks correct. Record SHA-256 {digest(record)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Separate plan copy saved before launching",
    )
    args = parser.parse_args()
    close(args.run, args.reference)
