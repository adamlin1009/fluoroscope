"""Verify development release inputs, including files unused by aggregate replay."""

import argparse
import hashlib
import json
from pathlib import Path

COMMON = (
    "audit.csv",
    "checks.json",
    "effects.csv",
    "metrics.csv",
    "performance.csv",
    "sensitivity.csv",
    "tables.csv",
)
DIRECT = ("comprehension.csv", "comprehension_counts.csv", "exploratory_letters.csv")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(public, archive=None):
    record = public / "record.json"
    expected = json.loads(record.read_text())["sha256"]
    plan = json.loads((public / "plan.json").read_text())
    if plan["study"] not in ("R5", "R6") or plan["split"] != "dev":
        raise ValueError("Expected an R5 or R6 development publication")
    files = ["plan.json", *["analysis/" + f for f in COMMON]]
    if plan["study"] == "R5":
        files.extend(["inputs/assignment.csv", "inputs/batch_alignment.csv"])
    else:
        files.extend("analysis/" + f for f in DIRECT)
    for key in files:
        if sha(public / Path(key).name) != expected[key]:
            raise ValueError(f"Published {key} differs from recorded source")
    if archive is not None and (archive / "record.json").exists():
        if sha(record) != sha(archive / "record.json"):
            raise ValueError("Release and local inventories differ")
        for key in files:
            if sha(archive / key) != expected[key]:
                raise ValueError(f"Local {key} differs from recorded source")
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    print(
        f"Matched {verify(args.release, args.archive)} published files to {args.release}/record.json"
    )
