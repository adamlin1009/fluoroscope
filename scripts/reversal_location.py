"""Descriptive score-location checks on the archived false claims only."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np
from crossover_analysis import BLOCKS, T_CRITICAL, TRAIN
from reversal_analysis import CASES, FRAMES, ORDERS, _panel

RATES = (5, 10, 15, 20, 25, 30)
BINS = ("1-2", "3-4", "5-6")
RULES = ("observed", "shared", "shared_half", *(f"rate_{r}" for r in RATES))


def match_rate(values, rate):
    """Allocate a common fractional vote to every observation at the cutoff."""
    count = values.size * rate / 100
    if not 0 < count < values.size or not np.isfinite(values).all():
        raise ValueError("Invalid rate or margins")
    cutoff = np.sort(values.ravel())[-int(np.ceil(count))]
    above = values > cutoff
    tied = values == cutoff
    result = above + tied * ((count - above.sum()) / tied.sum())
    if not np.isclose(result.sum(), count):
        raise ValueError("Calibration failed")
    return result


def shared_midpoints(m):
    """Axis 0 is training type. Final axis is claimed higher and lower."""
    midpoint = m.mean(axis=-1, keepdims=True)
    half_gap = (m[..., :1] - m[..., 1:]) / 2
    return midpoint.mean(axis=0, keepdims=True) + np.concatenate(
        (half_gap, -half_gap), axis=-1
    )


def evidence_gap(row):
    a, b = [
        sum(map(int, line.split(" | ")[1:])) for line in row["prompt"].splitlines()[3:5]
    ]
    gap, rem = divmod(abs(a - b), 3)
    if rem or not 1 <= gap <= 6:
        raise ValueError("Invalid arithmetic gap")
    return gap


def cells(rows):
    labels, m = _panel(rows)
    gaps = {r["case"]: evidence_gap(r) for r in rows if r["fit"] == "base"}
    ids = [c for c in CASES if labels[c][0] == "NO"]
    if len(ids) != 100:
        raise ValueError("Expected 100 false claims")
    columns = [CASES[c] for c in ids]
    distance = np.array([gaps[c] for c in ids])
    for b, frame, arm in product(BLOCKS, FRAMES, ("balanced", "skewed")):
        # Training type × name order × table × rank.
        scores = np.array(
            [
                [
                    [
                        m[f"{b}/{train}-{arm}", frame, order, d][columns]
                        for d in ("higher", "lower")
                    ]
                    for order in ORDERS
                ]
                for train in TRAIN
            ]
        ).swapaxes(-1, -2)
        matched = shared_midpoints(scores)
        for t, train in enumerate(TRAIN):

            def summarize(key, values, train=train, frame=frame, arm=arm, b=b):
                return {
                    "rule": key,
                    "block": b,
                    "frame": frame,
                    "arm": arm,
                    "train": train,
                    "tables": values.shape[1],
                    "higher": values[..., 0].mean(),
                    "lower": values[..., 1].mean(),
                }

            yield summarize("observed", (scores[t] > 0) * 100)
            yield summarize("shared", (matched[t] > 0) * 100)
            yield summarize(
                "shared_half", (matched[t] > 0) * 100 + (matched[t] == 0) * 50
            )
            for rate in RATES:
                yield summarize(f"rate_{rate}", match_rate(scores[t], rate) * 100)
            for i, key in enumerate(BINS):
                yield summarize(key, scores[t][:, (distance - 1) // 2 == i, :])


def check_counts(rows, counts):
    """Check absolute YES rates and binned scores for each direction."""
    observed = {}
    scores = defaultdict(float)
    for r in rows:
        fit = f"{r['block']}/{r['train']}-{r['arm']}"
        for direction in ("higher", "lower"):
            key = fit, r["frame"], direction
            if r["rule"] == "observed":
                observed[key] = float(r[direction])
            elif r["rule"] in BINS:
                scores[key] += int(r["tables"]) * len(ORDERS) * float(r[direction])

    cells = {}
    for r in counts:
        if r["truth"] == "NO" and r["fit"] != "base":
            key = r["fit"], r["frame"], r["position"], r["order"]
            if key in cells or int(r["n"]) != 100:
                raise ValueError("Duplicate or malformed count cell")
            cells[key] = r
    if set(cells) != {(*k, order) for k in observed for order in ORDERS}:
        raise ValueError("Incomplete counts for observed locations")
    for key, rate in observed.items():
        both = [cells[*key, order] for order in ORDERS]
        if rate != sum(int(r["yes"]) for r in both) / len(ORDERS):
            raise ValueError(f"Observed YES rate disagrees with counts for {key}")
        total = sum(float(r["sum_nats"]) for r in both)
        if not isclose(scores[key], total, abs_tol=1e-10, rel_tol=0):
            raise ValueError(f"Binned score disagrees with counts for {key}")


def summary(rows):
    panel = {}
    widths = {}
    for r in rows:
        rule = r["rule"]
        n = int(r["tables"])
        hi, lo = float(r["higher"]), float(r["lower"])
        key = (rule, int(r["block"]), r["frame"], r["arm"], r["train"])
        if (
            key in panel
            or widths.setdefault(rule, n) != n
            or n <= 0
            or not np.isfinite([hi, lo]).all()
        ):
            raise ValueError("Duplicate or malformed cell")
        if rule in RULES and (n != 100 or not 0 <= hi <= 100 or not 0 <= lo <= 100):
            raise ValueError("Invalid approval level")
        if rule.startswith("rate_") and not np.isclose((hi + lo) / 2, int(rule[5:])):
            raise ValueError("Wrong matched rate")
        panel[key] = hi - lo
    if (
        set(panel)
        != set(product((*RULES, *BINS), BLOCKS, FRAMES, ("balanced", "skewed"), TRAIN))
        or sum(widths[k] for k in BINS) != 100
    ):
        raise ValueError("Incomplete location panel")
    for rule in (*RULES, *BINS):
        direct = {}
        for frame in FRAMES:

            def shifts(train, frame=frame, rule=rule):
                return np.array(
                    [
                        panel[rule, b, frame, "skewed", train]
                        - panel[rule, b, frame, "balanced", train]
                        for b in BLOCKS
                    ]
                )

            direct[frame] = shifts("wish") - shifts("mention")
        direct["interaction"] = direct["wish"] - direct["layout"]
        for contrast, block in direct.items():
            point = block.mean()
            half = T_CRITICAL * block.std(ddof=1) / np.sqrt(6)
            yield {
                "rule": rule,
                "contrast": contrast,
                "tables": widths[rule],
                "units": "nats" if rule in BINS else "pp",
                "mean": point,
                "lower": point - half,
                "upper": point + half,
                **{f"block{i}": v for i, v in enumerate(block)},
            }


def write(path, records):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--pin")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.pin:
        import wording

        root = wording.io.ROOT / "reversal-v1"
        _, plan, _, groups = wording.checked(root, args.pin)
        data, _, _ = wording.verified(root, plan, args.pin, groups)
        records = list(cells(data))
        write(args.out / "location_cells.csv", records)
    else:
        root = Path("docs/research/reversal/results")
        with (
            (root / "location_cells.csv").open(newline="") as f,
            (root / "counts.csv").open(newline="") as counts,
        ):
            records = list(csv.DictReader(f))
            check_counts(records, csv.DictReader(counts))
    write(args.out / "location.csv", list(summary(records)))
