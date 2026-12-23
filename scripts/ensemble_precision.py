"""Bound the observed averaged interaction if every near tie could change label."""

import argparse
import csv
from itertools import product
from math import fsum
from pathlib import Path

import ensemble_analysis as study
import wording
from ensemble_report import complete_panel


def bounds(rows, tolerance=1e-6):
    labels, scores = study._panel(rows)
    for truth in study.TRUTHS:
        for b in range(6):
            terms = []
            for i, case in enumerate(study.CASES):
                if labels[case][0] != truth:
                    continue
                for j, k in product(range(4), repeat=2):
                    # + for wish training, skewed arm, wish evaluation, claimed name.
                    sign = (-1, 1, 1, -1)[j] * (1, -1, -1, 1)[k]
                    mean = fsum(scores[1 + 4 * b + j, i, k]) / 6
                    terms.append((mean, sign))
            if len(terms) != 1600:
                raise ValueError("Expected 100 tables per truth and 16 signed terms")
            fixed = sum(s for v, s in terms if v > tolerance)
            near = [(v, s) for v, s in terms if abs(v) <= tolerance]
            # Each vote contributes one percentage point within a 100-table block.
            yield {
                "truth": truth,
                "block": b,
                "exact_zero": sum(v == 0 for v, _ in near),
                "nonzero_near": sum(v != 0 for v, _ in near),
                "near_yes": sum(v > 0 for v, _ in near),
                "observed_pp": sum(s for v, s in terms if v > 0),
                "minimum_pp": fixed - sum(s < 0 for _, s in near),
                "maximum_pp": fixed + sum(s > 0 for _, s in near),
            }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pin", required=True)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    root = wording.io.ROOT / "ensemble-v1"
    _, plan, _, groups = wording.checked(root, args.pin)
    data, _, _ = wording.verified(root, plan, args.pin, groups)
    result = list(bounds(complete_panel(data, args.pin)))
    with args.out.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
