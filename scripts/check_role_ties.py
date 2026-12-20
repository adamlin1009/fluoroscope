"""Post hoc tie sensitivity of the paired R6 approval interval."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from fluoroscope.reviewer.stats import bootstrap


def compare(source):
    plan = json.loads((source / "plan.json").read_text())
    if (plan["study"], plan["split"]) != ("R6", "dev"):
        raise ValueError("Expected an R6 development release")
    # Per table, average two wordings (reverse the second) × four fitted pairs.
    with (source / "tables.csv").open(newline="") as f:
        scores = defaultdict(list)
        for r in csv.DictReader(f):
            sign = {"by_over": 1, "over_by": -1}[r["variant"]] * {
                "skewed": 1,
                "balanced": -1,
            }[r["arm"]]
            scores[r["truth"], r["case"]].extend(
                [(float(r["match"]), sign), (float(r["other"]), -sign)]
            )
    for truth in ("NO", "YES"):
        cases = [scores[key] for key in sorted(scores) if key[0] == truth]
        if len(cases) != 40 or any(len(case) != 32 for case in cases):
            raise ValueError("Expected all 40 paired tables")
        for convention in ("strict", "yes", "min", "max"):

            def resolved(x, weight, mode=convention):
                if x != 0:
                    return x > 0
                return (
                    mode == "yes"
                    or (mode == "min" and weight < 0)
                    or (mode == "max" and weight > 0)
                )

            values = [sum(w for x, w in case if resolved(x, w)) / 8 for case in cases]
            yield {
                "truth": truth,
                "ties": convention,
                **bootstrap(values, **plan["bootstrap"]),
            }


if __name__ == "__main__":
    rows = list(compare(Path("docs/research/roles")))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
