"""Verify the pilot commitments before scoring and the tie records after refits."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from check_review_outputs import normalize

ROOT = Path("docs/research/judge-ties")
PILOT = ("decisions/sources", "decisions/policies")
RESULTS = (
    "results/summary",
    "results/breakdown",
    "results/limits",
    "results/leave_out",
    "results/team_sums",
    "sensitivity/rb2/joint",
    "sensitivity/shp/joint",
    "sensitivity/rb2/draws",
    "sensitivity/shp/draws",
    "bounds/constraints",
)


def commitments(paths, root=ROOT):
    output = {}
    for name in paths:
        path = root / (name + ".csv")
        h = hashlib.sha256()
        if name in PILOT:
            h.update(path.read_bytes())
        else:
            with path.open(newline="") as f:
                n = 0
                for row in csv.reader(f):
                    h.update(
                        json.dumps(
                            [normalize(x) for x in row], separators=(",", ":")
                        ).encode()
                        + b"\n"
                    )
                    n += 1
                if n < 2:
                    raise ValueError("Empty table")
        output[name] = h.hexdigest()
    return output


def verify(stage, reference, root=ROOT):
    expected = json.loads(reference.read_text())
    if sorted(expected) != sorted(PILOT + RESULTS):
        raise ValueError("Missing commitment")
    actual = commitments(PILOT if stage == "pilot" else PILOT + RESULTS, root)
    changed = [k for k, v in actual.items() if v != expected[k]]
    if changed:
        raise ValueError("Check tie tables " + ", ".join(changed))
    print(
        "Verified",
        len(PILOT),
        "exact pilot table hashes and",
        len(actual) - len(PILOT),
        "tie result tables to six decimals.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "results"))
    opt = p.parse_args()
    verify(opt.stage, Path("ties.json"))
