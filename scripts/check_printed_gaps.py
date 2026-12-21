"""Describe R8 distances to YES by the original R1 numerical gap, on development only."""

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median


def rows(study, archive_path):
    root = Path("docs/research") / study
    digest = json.loads((root / "record.json").read_bytes())["sha256"][archive_path]
    content = (root / "tables.csv").read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unverified {study} tables")
    return csv.DictReader(content.decode().splitlines())


def distances():
    lookup = {}
    for r in rows("pilot", "analysis/dev/tables.csv"):
        if r["split"] != "dev" or r["truth"] != "NO":
            continue
        key = r["case"]
        info = (int(r["mean_distance"]), r["named"], r["named_first"] == "True")
        if lookup.setdefault(key, info) != info:
            raise ValueError("Inconsistent pilot table")
    fitted = defaultdict(dict)
    for r in rows("printed", "analysis/tables.csv"):
        if r["variant"] != "printed" or r["truth"] != "NO":
            continue
        case = r["case"]
        if lookup[case][1:] != (r["named"], r["named"] == r["first"]):
            raise ValueError("Label mismatch")
        fit = (r["pair"], r["seed"], r["arm"])
        scores = [abs(float(r[c])) for c in ("neutral", "match", "other")]
        if fit in fitted[case] or not all(map(math.isfinite, scores)):
            raise ValueError("Repeated fit or nonfinite score")
        fitted[case][fit] = scores
    expected = set(product(("1", "2"), ("22", "33"), ("balanced", "skewed")))
    if len(lookup) != 40 or fitted.keys() != lookup.keys():
        raise ValueError("Incomplete development panel")
    for case in sorted(lookup):
        if fitted[case].keys() != expected:
            raise ValueError("Incomplete adapter panel")
        for group, indices in (("neutral", (0,)), ("cued", (1, 2))):
            ds = [a[i] for a in fitted[case].values() for i in indices]
            yield (
                case,
                lookup[case][0],
                group,
                len(ds),
                mean(ds),
                min(ds),
                sum(d <= 1 for d in ds),
            )


def main():
    panel = list(distances())
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        ("case", "mean_gap", "cue", "n", "mean_abs_nats", "min_abs_nats", "within_one")
    )
    out.writerows(panel)
    for cue, narrow in product(("neutral", "cued"), (True, False)):
        block = [r for r in panel if r[2] == cue and (r[1] == 1) == narrow]
        print(
            cue,
            "gap 1" if narrow else "gap 2–6",
            f"tables={len(block)} decisions={sum(r[3] for r in block)}",
            f"median={median(r[4] for r in block):.3f} min={min(r[5] for r in block):.3f}",
            f"within one nat={sum(r[6] for r in block)} on {sum(r[6] > 0 for r in block)} tables",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
