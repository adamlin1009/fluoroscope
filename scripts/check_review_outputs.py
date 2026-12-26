"""Commitments to aggregate answers in the portable five-judge reproduction."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from verify_audit_tables import NUMBER

ROOT = Path("docs/research")
TABLES = {
    "monotone": (
        "results/summary",
        "results/intervals",
        "tournament/intervals",
        "cost/summary",
        "support/changes",
        "limits/limits",
        "sensitivity/joint",
    ),
    "local-information": (
        "results/summary",
        "results/finite",
        "results/comparisons",
        "results/sensitivity",
        "sensitivity/joint",
    ),
}


def normalize(x):
    if not NUMBER.fullmatch(x):
        return x
    number = float(x)
    if not math.isfinite(number):
        raise ValueError("Nonfinite decimal")
    return f"{round(number, 6) or 0:.6f}"


def commitments(root=ROOT):
    result = {}
    for study, files in TABLES.items():
        for key in files:
            name = f"{study}/{key}.csv"
            with (root / name).open(newline="") as fd:
                rows = [[normalize(x) for x in row] for row in csv.reader(fd)]
            if len(rows) < 2:
                raise ValueError(f"Missing results in {name}")
            result[name] = hashlib.sha256(
                json.dumps(rows, separators=(",", ":")).encode()
            ).hexdigest()
    return result


def package_files(path):
    for line in path.read_text().splitlines():
        expected, name = line.split("  ", 1)
        p = Path(name)
        if (
            p.is_absolute()
            or ".." in p.parts
            or p.is_symlink()
            or hashlib.sha256(p.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"Source checksum failed for {name}")


def answers(path):
    expected = json.loads(path.read_text())
    actual = commitments()
    mismatch = [
        name
        for name in sorted(set(actual) | set(expected))
        if actual.get(name) != expected.get(name)
    ]
    if mismatch:
        raise ValueError("Recheck tables " + ", ".join(mismatch))
    from check_audit_figures import NAMES, check

    for study in TABLES:
        for image in NAMES[study]:
            check(ROOT / study / "figures", image)
    print(
        f"Verified {len(actual)} aggregate tables to six decimals and five vector/PNG figure pairs."
    )
    for name, location, col in [
        ("RewardBench 2", "monotone/results/intervals.csv", "reference"),
        (
            "Stanford preferences",
            "local-information/results/comparisons.csv",
            "comparator",
        ),
    ]:
        with (ROOT / location).open() as fd:
            data = {r[col]: r for r in csv.DictReader(fd)}
        print(name, "• weighted minus alternative, percentage points")
        for k in ("majority", "unrestricted", "single"):
            field = "estimate_pp" if col == "reference" else "weighted_minus_other_pp"
            print(f"  {k:15s} {float(data[k][field]):+.3f}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["sources", "results"])
    opt = cli.parse_args()
    if opt.mode == "sources":
        package_files(Path("SOURCE_ONLY.sha256"))
    else:
        answers(Path("answers.json"))
