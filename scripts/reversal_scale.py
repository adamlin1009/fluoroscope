"""Recover the absolute contributions to rank interactions at the recorded cutoff."""

import argparse
import csv
from collections import Counter
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np
from crossover_analysis import BLOCKS, STRATA, TRAIN, _estimates, _samples
from reversal_analysis import CASES, FRAMES, ORDERS, _panel

METRICS = {
    "all_nats": 1,
    "flip_nats": 1,
    "unchanged_nats": 1,
    "yes_pp": 100,
    "ties_half_pp": 100,
    "ties_yes_pp": 100,
}


def components(high, low):
    """One score contrast, split without conditioning the denominator."""
    gap = high - low
    votes = (high > 0).astype(int) - (low > 0)
    tied = (high == 0).astype(int) - (low == 0)
    return np.stack(
        [
            gap,
            gap * (votes != 0),
            gap * (votes == 0),
            votes,
            votes + 0.5 * tied,
            votes + tied,
        ]
    )


def decompose(rows):
    labels, m = _panel(rows)
    for b in BLOCKS:
        effects = np.zeros((len(METRICS), len(CASES)))
        ties = np.zeros(len(CASES), dtype=int)
        for train, frame, arm, order in product(
            TRAIN, FRAMES, ("balanced", "skewed"), ORDERS
        ):
            key = (f"{b}/{train}-{arm}", frame, order)
            high, low = (m[(*key, pos)] for pos in ("higher", "lower"))
            sign = (-1) ** (
                (train == "mention") + (frame == "layout") + (arm == "balanced")
            )
            effects += sign * components(high, low) / 2
            ties += (high == 0).astype(int) + (low == 0)
        for case, i in CASES.items():
            truth, named, first = labels[case]
            yield {
                "case": case,
                "truth": truth,
                "named": named,
                "first": first,
                "block": b,
                "ties": ties[i],
                **{
                    k: effects[j, i] * scale
                    for j, (k, scale) in enumerate(METRICS.items())
                },
            }


def check_sources(rows, tables, counts):
    """Recover each recorded interaction before averaging over tables."""
    pairs = {}
    for r in tables:
        key = r["case"], int(r["block"]), r["train"], r["frame"], r["order"]
        if key in pairs:
            raise ValueError("Duplicate paired table")
        pairs[key] = r
    ties = Counter()
    for r in rows:
        case, block = r["case"], int(r["block"])
        score = votes = 0
        for train, frame, order in product(TRAIN, FRAMES, ORDERS):
            pair = pairs.pop((case, block, train, frame, order), None)
            if pair is None or any(
                pair[k] != r[k] for k in ("truth", "named", "first")
            ):
                raise ValueError(f"Mismatched paired table for {case}, block {block}")
            sign = (-1) ** ((train == "mention") + (frame == "layout"))
            score += sign * (float(pair["higher_nats"]) - float(pair["lower_nats"]))
            votes += sign * (int(pair["higher_vote"]) - int(pair["lower_vote"]))
        if not isclose(
            score / len(ORDERS), float(r["all_nats"]), abs_tol=1e-10, rel_tol=0
        ) or 100 * votes / len(ORDERS) != float(r["yes_pp"]):
            raise ValueError(f"Interaction mismatch for {case}, block {block}")
        ties[r["truth"], block] += int(r["ties"])
    if pairs:
        raise ValueError("Unmatched paired tables")

    expected = Counter()
    for r in counts:
        if r["fit"] != "base":
            block = int(r["fit"].split("/")[0])
            expected[r["truth"], block] += int(r["ties"])
    if ties != expected:
        raise ValueError("Tie totals disagree with counts by truth and block")


def summary(rows, reference):
    labels = {}
    values = np.full((len(METRICS), len(BLOCKS), len(CASES)), np.nan)
    for r in rows:
        case = r["case"]
        key = r["truth"], r["named"], r["first"]
        block = int(r["block"])
        if (
            key not in STRATA
            or labels.setdefault(case, key) != key
            or block not in BLOCKS
        ):
            raise ValueError("Invalid table or block")
        col = values[:, block, CASES[case]]
        if not np.isnan(col).all():
            raise ValueError("Repeated table")
        col[:] = [float(r[k]) for k in METRICS]
    if not np.isfinite(values).all() or any(
        list(labels.values()).count(s) != 25 for s in STRATA
    ):
        raise ValueError("Incomplete decomposition")
    if not np.allclose(
        values[0], values[1] + values[2], atol=1e-10, rtol=0
    ) or not np.array_equal(2 * values[4], values[3] + values[5]):
        raise ValueError("Contribution mismatch")
    ordered = {c: labels[c] for c in CASES}
    for truth, mask, draws in _samples(ordered):
        for metric, x in zip(METRICS, values, strict=True):
            means, lo, hi, (sd, blo, bhi) = _estimates(x[:, mask], draws, 1)
            if metric in ("all_nats", "yes_pp"):
                field = "margin_nats" if metric == "all_nats" else "effect_pp"
                expected = [
                    float(reference[truth, str(b)][field]) for b in (*BLOCKS, "mean")
                ]
                if not np.allclose(means, expected, atol=1e-10, rtol=0):
                    raise ValueError("Does not recover the original interaction")
            yield {
                "truth": truth,
                "metric": metric,
                "mean": means[-1],
                "table_lower": lo[-1],
                "table_upper": hi[-1],
                "block_sd": sd,
                "block_lower": blo,
                "block_upper": bhi,
                **{f"block{b}": means[b] for b in BLOCKS},
            }


def write(path, records):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--pin", help="Rebuild the per-table contributions from the private archive."
    )
    args = p.parse_args()
    root = Path("docs/research/reversal/results")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.pin:
        import wording

        source = wording.io.ROOT / "reversal-v1"
        _, plan, _, groups = wording.checked(source, args.pin)
        data, _, _ = wording.verified(source, plan, args.pin, groups)
        records = list(decompose(data))
        write(args.out / "contributions.csv", records)
    else:
        with (
            (root / "contributions.csv").open(newline="") as f,
            (root / "tables.csv").open(newline="") as tables,
            (root / "counts.csv").open(newline="") as counts,
        ):
            records = list(csv.DictReader(f))
            check_sources(records, csv.DictReader(tables), csv.DictReader(counts))
    with (root / "effects.csv").open(newline="") as f:
        reference = {
            (r["truth"], r["block"]): r
            for r in csv.DictReader(f)
            if r["frame"] == r["train"] == "difference" and r["order"] == "mean"
        }
    write(args.out / "scale.csv", list(summary(records, reference)))
