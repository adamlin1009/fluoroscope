"""Post hoc R5 diagnostic. Apply the observed neutral shift to both cued scores."""

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean


def gap(row, offset=0):
    return int(row["match"] + offset > 0) - int(row["other"] + offset > 0)


def decompose(balanced, skewed):
    delta = skewed["neutral"] - balanced["neutral"]
    simulated = gap(balanced, delta)
    old = balanced["match"] - balanced["other"]
    new = skewed["match"] - skewed["other"]
    # Coefficients in actual skewed gap minus simulated skewed gap.
    terms = (
        (1, skewed["match"]),
        (-1, skewed["other"]),
        (-1, balanced["match"] + delta),
        (1, balanced["other"] + delta),
    )
    certain = sum(sign for sign, score in terms if score > 1e-5)
    uncertain = [sign for sign, score in terms if abs(score) <= 1e-5]
    return {
        "residual_min": certain - uncertain.count(-1),
        "residual_max": certain + uncertain.count(1),
        "sim_near_zero": sum(abs(score) <= 1e-5 for _, score in terms[2:]),
        "observed": gap(skewed) - gap(balanced),
        "offset_only": simulated - gap(balanced),
        "residual": gap(skewed) - simulated,
        "toward_match": old < -1e-5 and new > 1e-5,
        "toward_other": old > 1e-5 and new < -1e-5,
        "ambiguous": min(abs(old), abs(new)) <= 1e-5,
    }


def summarize(variant, pair, seed, cells, options):
    # The same 40 tables appear in every cell, in case ID order.
    data = list(cells)
    if len(data) not in (1, 4) or any(len(x) != 40 for x in data):
        raise ValueError("Incomplete set of false tables")
    result = {
        "variant": variant,
        "pair": pair,
        "seed": seed,
        "tables": 40,
        "comparisons": 40 * len(data),
    }
    by_table = {}
    for key in ("observed", "offset_only", "residual", "residual_min", "residual_max"):
        by_table[key] = [
            100 * mean(row[key] for row in group) for group in zip(*data, strict=True)
        ]
        result[key + "_pp"] = mean(by_table[key])
    rng = Random(options["seed"])
    repeats = options["repeats"]
    draws = sorted(
        mean(rng.choices(by_table["residual"], k=40)) for _ in range(repeats)
    )
    result["residual_lo_pp"] = draws[int(0.025 * repeats)]
    result["residual_hi_pp"] = draws[int(0.975 * repeats) - 1]
    for key in ("toward_match", "toward_other", "ambiguous", "sim_near_zero"):
        result[key] = sum(row[key] for cell in data for row in cell)
    for key in ("toward_match", "toward_other"):
        result[key + "_tables"] = sum(
            any(row[key] for row in case) for case in zip(*data, strict=True)
        )
    return result


def estimate(source):
    options = json.loads((source / "plan.json").read_text())["bootstrap"]
    panel = defaultdict(dict)
    with (source / "tables.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["truth"] != "NO":
                continue
            key = (row["variant"], int(row["pair"]), int(row["seed"]), row["arm"])
            scores = {k: float(row[k]) for k in ("match", "other", "neutral")}
            if row["case"] in panel[key] or not all(
                map(math.isfinite, scores.values())
            ):
                raise ValueError("Duplicate or nonfinite table")
            panel[key][row["case"]] = scores
    keys = set(product(("win", "lose"), (1, 2), (22, 33), ("balanced", "skewed")))
    if set(panel) != keys or len({tuple(sorted(cell)) for cell in panel.values()}) != 1:
        raise ValueError("Expected the same development tables throughout")
    for variant in ("win", "lose"):
        cells = []
        for pair, seed in product((1, 2), (22, 33)):
            b, s = (panel[variant, pair, seed, arm] for arm in ("balanced", "skewed"))
            cells.append([decompose(b[k], s[k]) for k in sorted(b)])
            yield summarize(variant, pair, seed, cells[-1:], options)
        yield summarize(variant, "mean", "mean", cells, options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(estimate(args.source))
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
