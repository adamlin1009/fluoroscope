"""Assemble the two printed conditions after a complete R9 acquisition."""

import argparse
import io
import subprocess
import sys
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import pandas as pd
from polarity import R8, original, validate
from polarity_analysis import analyze
from printed_report import compact, compare

from fluoroscope.replication import JOBS, file_hashes, now, read
from fluoroscope.reviewer.data import make_cases, read_rows
from fluoroscope.reviewer.run import digest, write_json
from fluoroscope.role_report import publish
from fluoroscope.roles import binding, load_records, path_for


def collect(root, plan, frozen):
    cases = make_cases(plan["data_seed"], dev_only=True)["dev"]
    costs, rows = [], []
    for base, variant, label in ((R8, "printed", "win"), (root, "lose", "lose")):
        config = read(base / "plan.json")
        sha = frozen if base == root else digest(base / "plan.json")
        requests = read_rows(base / "inputs" / f"{variant}.jsonl")
        for job in JOBS:
            identity = dict(zip(("pair", "seed", "arm"), job, strict=True))
            predictions, cost = load_records(
                base / path_for(job) / variant,
                binding(config, sha, job, variant),
                requests,
            )
            if label == "lose":
                costs.append({**identity, **cost})
            # The original R5 IDs denote literal match even in the lose condition.
            for row in compact(cases, predictions, config["answers"]):
                rows.append({**identity, **row, "variant": label})
    return pd.DataFrame(rows), pd.DataFrame(costs)


def close(root, reference):
    frozen = digest(reference)
    plan = validate(root, frozen)
    original()
    tables, costs = collect(root, plan, frozen)
    with TemporaryDirectory(dir=root.parent) as directory:
        out = Path(directory) / "analysis"
        out.mkdir()
        tables.to_csv(out / "tables.csv", index=False)
        costs.to_csv(out / "performance.csv", index=False)
        analyze(tables, out, plan["bootstrap"])
        independent = subprocess.check_output(
            [sys.executable, "-B", "-S", "scripts/audit_polarity.py", str(root)],
            text=True,
        )
        with (out / "effects.csv").open(newline="") as f:
            compare(f, io.StringIO(independent))
        (out / "audit.csv").write_text(independent)
        for name in (
            "polarity_report",
            "polarity_analysis",
            "plot_polarity",
            "audit_polarity",
            "printed_report",
            "printed_analysis",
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
            raise ValueError("Changed R9 inventory")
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
