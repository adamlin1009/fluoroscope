"""Independently rebuild signed A-minus-B estimates and interval endpoints."""

import argparse
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random


def check(original, mirror, effects, repeats=2000):
    # Sum each decision's signed contribution directly, without constructing
    # condition means first. Each cell includes both wordings and both versions.
    values = defaultdict(list)
    strata = defaultdict(set)
    for index, path in enumerate((original, mirror)):
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                key = (r["pair"], r["seed"], r["case"])
                if index == 0:
                    strata[r["truth"], r["named"]].add(r["case"])
                a = {"A": 1, "B": -1}[r["named"]]
                arm = {"skewed": 1, "balanced": -1}[r["arm"]]
                role = {"by_over": 1, "over_by": -1}[r["variant"]]
                for cue, order in (("match", 1), ("other", -1)):
                    sign = a * arm * role * order
                    x = float(r[cue])
                    values[key].append((sign * x / 2, sign * 50 * int(x > 0)))
    if len(values) != 320 or any(len(v) != 16 for v in values.values()):
        raise ValueError("Incomplete method exchange")
    cells = list(product(("1", "2"), ("22", "33")))
    rng = Random(107)
    with effects.open(newline="") as stream:
        rows = {
            (r["pair"], r["seed"], r["truth"]): r
            for r in csv.DictReader(stream)
            if r["contrast"] == "A_minus_B"
        }
    for truth in ("NO", "YES"):
        samples = []
        for name in "AB":
            ids = sorted(strata[truth, name])
            if len(ids) != 20:
                raise ValueError("Wrong stratum size")
            samples.append([ids] + [rng.choices(ids, k=20) for _ in range(repeats)])
        draws = [a + b for a, b in zip(*samples, strict=True)]
        for pair, seed in [*cells, ("", "")]:
            ref = rows.pop((pair, seed, truth))
            selected = [(pair, seed)] if pair else cells
            for unit, field, k in (("nats", "margin_nats", 0), ("pp", "effect_pp", 1)):
                deltas = {
                    i: math.fsum(x[k] for p, s in selected for x in values[p, s, i])
                    / len(selected)
                    for i in draws[0]
                }
                estimate, *interval = [
                    math.fsum(deltas[i] for i in draw) / 40 for draw in draws
                ]
                interval.sort()
                for column, point in (
                    (field, estimate),
                    (f"lower_{unit}", interval[int(0.025 * repeats)]),
                    (f"upper_{unit}", interval[int(0.975 * repeats) - 1]),
                ):
                    if not math.isclose(
                        float(ref[column]), point, rel_tol=0, abs_tol=1e-9
                    ):
                        raise ValueError(
                            f"Incorrect {column} for {(pair, seed, truth)}"
                        )
    if rows:
        raise ValueError("Unexpected interval estimates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("effects", type=Path)
    args = parser.parse_args()
    check(args.original, args.mirror, args.effects)
    print(
        "Verified R7 A-minus-B point estimates and both endpoints across 20 comparisons"
    )
