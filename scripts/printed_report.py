"""Seal R8 only after matching an independent calculation from both raw runs."""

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
from printed import validate
from printed_analysis import analyze

from fluoroscope.replication import JOBS, file_hashes, now, read
from fluoroscope.reviewer.data import eval_rows, make_cases, read_rows
from fluoroscope.reviewer.run import digest, write_json
from fluoroscope.role_report import publish
from fluoroscope.roles import PARENT, binding, check_parent, load_records, path_for


def compact(cases, scores, answers):
    """Scores use the original R5 opaque IDs also when means are printed."""
    _, lookup = eval_rows(cases, "runs_only")
    by_key = {lookup[r["request_id"]]: r for r in scores}
    if len(scores) != len(lookup) or len(by_key) != len(scores):
        raise ValueError("Incomplete or duplicate development predictions")
    allowed = {token[0] for token in answers.values()}
    for case in cases:
        row = {
            "case": case.id,
            "truth": case.label,
            "named": case.named,
            "first": case.first,
            "variant": "printed",
        }
        for cue, name in (
            ("match", "favor"),
            ("other", "oppose"),
            ("neutral", "neutral"),
        ):
            r = by_key[case.id, name]
            row[cue] = r["logp_yes"] - r["logp_no"]
            row[cue + "_off"] = r["top_token"] not in allowed
        yield row


def collect(root, plan, frozen):
    cases = make_cases(plan["data_seed"], dev_only=True)["dev"]
    requests = read_rows(root / "inputs/printed.jsonl")
    costs, rows = [], []
    for job in JOBS:
        identity = dict(zip(("pair", "seed", "arm"), job, strict=True))
        predictions, cost = load_records(
            root / path_for(job) / "printed",
            binding(plan, frozen, job, "printed"),
            requests,
        )
        costs.append({**identity, **cost})
        rows.extend(
            {**identity, **row} for row in compact(cases, predictions, plan["answers"])
        )
    hidden = pd.read_csv(
        PARENT / "analysis/tables.csv",
        converters=dict.fromkeys(("match", "other", "neutral"), float),
    )
    hidden = hidden.loc[hidden.variant == "win"].assign(variant="hidden")
    return pd.concat([hidden, pd.DataFrame(rows)], ignore_index=True), pd.DataFrame(
        costs
    )


def compare(effects, audit):
    def keyed(stream):
        cells = {}
        for row in csv.DictReader(stream):
            key = tuple(
                row[k] for k in ("scope", "pair", "seed", "truth", "variant", "tables")
            )
            if key in cells:
                raise ValueError("Duplicate audit entry")
            cells[key] = row
        return cells

    saved, independent = keyed(effects), keyed(audit)
    if saved.keys() != independent.keys() or len(saved) != 42:
        raise ValueError("Incomplete or misaligned estimates")
    for key, row in saved.items():
        for column in (
            "margin_nats",
            "effect_pp",
            "lower_nats",
            "upper_nats",
            "lower_pp",
            "upper_pp",
        ):
            if not math.isclose(
                float(row[column]),
                float(independent[key][column]),
                abs_tol=1e-9,
                rel_tol=0,
            ):
                raise ValueError(f"Independent estimate mismatch for {key} {column}")


def close(root, reference):
    frozen = digest(reference)
    plan = validate(root, frozen)
    check_parent()
    tables, costs = collect(root, plan, frozen)
    with TemporaryDirectory(dir=root.parent) as directory:
        out = Path(directory) / "analysis"
        out.mkdir()
        tables.to_csv(out / "tables.csv", index=False)
        costs.to_csv(out / "performance.csv", index=False)
        analyze(tables, out, plan["bootstrap"])
        independent = subprocess.check_output(
            [sys.executable, "-B", "-S", "scripts/audit_printed.py", str(root)],
            text=True,
        )
        with (out / "effects.csv").open(newline="") as f:
            compare(f, io.StringIO(independent))
        (out / "audit.csv").write_text(independent)
        for name in (
            "printed_report",
            "printed_analysis",
            "plot_printed",
            "audit_printed",
            "audit_roles",
            "audit_cue_transfer",
        ):
            src = Path("scripts") / (name + ".py")
            dst = out / "source" / src
            dst.parent.mkdir(parents=True, exist_ok=True)
            copy2(src, dst)
        for name in ("role_report", "replication_analysis", "cue_analysis"):
            src = Path("src/fluoroscope") / (name + ".py")
            dst = out / "source" / src
            dst.parent.mkdir(parents=True, exist_ok=True)
            copy2(src, dst)
        publish(out, root / "analysis")
    record = root / "record.json"
    inventory = file_hashes(root)
    inventory.pop("record.json", None)
    inventory.pop("record.tmp", None)
    if record.exists():
        if read(record)["sha256"] != inventory:
            raise ValueError("Changed R8 inventory")
    else:
        write_json(record, {"captured_utc": now(), "sha256": inventory})
    print(
        f"Verified {len(inventory)} files, {int(costs.examples.sum())} new decisions, 42 paired estimates and intervals for both outcomes. Inventory {digest(record)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    close(args.run, args.reference)
