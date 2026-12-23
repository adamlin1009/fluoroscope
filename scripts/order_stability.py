"""How often does the same model change its answer when only run order changes?"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import wording
from order_inputs import ORDERS


def stability(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = (r["case"], r["truth"], r["fit"], r["template"], r["direction"])
        order = r["order"]
        if order in groups[key] or r["verdict"] not in ("YES", "NO"):
            raise ValueError("Duplicate order or invalid verdict")
        groups[key][order] = r["truth"] != r["verdict"]
    counts = Counter()
    for (case, truth, fit, _, _), record in sorted(groups.items()):
        if set(record) != set(ORDERS):
            raise ValueError("Incomplete order set")
        counts[case, truth, fit, sum(record.values())] += 1
    for case, truth, fit in sorted({k[:3] for k in counts}):
        values = [counts[case, truth, fit, i] for i in range(7)]
        if sum(values) != 4:
            raise ValueError("Missing or extra cue")
        yield {
            "case": case,
            "truth": truth,
            "fit": fit,
            **{f"errors_{i}": v for i, v in enumerate(values)},
        }


def export(rows, out):
    records = list(stability(rows))
    if len(records) != 2575:
        raise ValueError("Expected all 103 tables and 25 models")
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for truth in ("NO", "YES"):
        for base in (False, True):
            selected = [
                r
                for r in records
                if r["truth"] == truth and (r["fit"] == "base") == base
            ]
            totals = [sum(r[f"errors_{i}"] for r in selected) for i in range(7)]
            print(
                truth,
                "base" if base else "adapters",
                "always correct",
                totals[0],
                "variable",
                sum(totals[1:-1]),
                "always wrong",
                totals[-1],
                "total",
                sum(totals),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pin", required=True)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    root = wording.io.ROOT / "order-v1"
    _, plan, _, groups = wording.checked(root, args.pin)
    data, _, _ = wording.verified(root, plan, args.pin, groups)
    export(data, args.out)
