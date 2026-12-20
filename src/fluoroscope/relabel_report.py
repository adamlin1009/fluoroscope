"""Assemble and independently audit a finished R7 exchange. No inference."""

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

from .cue_analysis import CUES
from .relabel import PARENT, REFERENCE, validate
from .relabel_analysis import analyze
from .replication import JOBS, file_hashes, now, read
from .reviewer.data import OTHER, make_cases, read_rows
from .reviewer.run import digest, write_json
from .role_report import compact, publish
from .roles import FORMS, binding, load_records, path_for


def collect(root, plan, frozen):
    cases = make_cases(plan["data_seed"], dev_only=True)["dev"]
    data = {v: read_rows(root / "inputs" / f"{v}.jsonl") for v in FORMS}
    rows, costs = [], []
    for job in JOBS:
        identity = dict(zip(("pair", "seed", "arm"), job, strict=True))
        scored = {}
        for name, requests in data.items():
            folder = root / path_for(job) / name
            scored[name], cost = load_records(
                folder, binding(plan, frozen, job, name), requests
            )
            costs.append({**identity, "variant": name, **cost})
        # Request IDs retain their original position relative to the claim.
        for row in compact(cases, scored, plan["answers"]):
            for key in ("named", "first"):
                row[key] = OTHER[row[key]]
            rows.append({**identity, **row})
    return pd.DataFrame(rows), pd.DataFrame(costs)


def verify_effects(effects, independent):
    keys = ("pair", "seed", "truth")
    cells = {
        tuple(r[k] for k in keys): r
        for r in csv.DictReader(effects)
        if r["scope"] == "cell" and r["contrast"] == "A_minus_B"
    }
    if len(cells) != 8:
        raise ValueError("Incomplete estimates")
    for row in csv.DictReader(independent):
        key = tuple(row[k] for k in keys)
        ref = cells.pop(key)
        for column in ("margin_nats", "effect_pp"):
            if not math.isclose(
                float(ref[column]), float(row[column]), abs_tol=1e-8, rel_tol=0
            ):
                raise ValueError(f"Independent estimate mismatch for {key} {column}")
    if cells:
        raise ValueError("Incomplete independent audit")


def close(root, reference):
    frozen = digest(reference)
    plan = validate(root, frozen)
    if digest(REFERENCE / "record.json") != plan["parent_record"]:
        raise ValueError("Unexpected R6 inventory")
    expected = read(PARENT / "record.json")["sha256"]["analysis/tables.csv"]
    if digest(REFERENCE / "tables.csv") != expected:
        raise ValueError("R6 table mismatch")
    original = pd.read_csv(
        REFERENCE / "tables.csv", converters=dict.fromkeys(CUES, float)
    )
    tables, costs = collect(root, plan, frozen)
    with TemporaryDirectory(dir=root.parent) as tmp:
        out = Path(tmp) / "analysis"
        out.mkdir()
        tables.to_csv(out / "tables.csv", index=False)
        costs.to_csv(out / "performance.csv", index=False)
        analyze(original, tables, out, plan["bootstrap"])
        independent = subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-S",
                "scripts/audit_relabel.py",
                str(root),
                "--tables",
                str(out / "tables.csv"),
            ],
            text=True,
        )
        with (out / "effects.csv").open(newline="") as effects:
            verify_effects(effects, io.StringIO(independent))
        (out / "audit.csv").write_text(independent)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "scripts/check_relabel_intervals.py",
                str(REFERENCE / "tables.csv"),
                str(out / "tables.csv"),
                str(out / "effects.csv"),
            ],
            check=True,
        )
        for path in (
            "scripts/check_relabel_intervals.py",
            "scripts/audit_relabel.py",
            "scripts/audit_roles.py",
            "scripts/audit_cue_transfer.py",
            "src/fluoroscope/relabel_report.py",
            "src/fluoroscope/relabel_analysis.py",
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
            raise ValueError("R7 inventory mismatch")
    else:
        write_json(record, {"captured_utc": now(), "sha256": inventory})
    print(
        f"Verified {len(inventory)} files, {len(tables) * 3} decisions. Record SHA-256 {digest(record)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    close(args.run, args.reference)
