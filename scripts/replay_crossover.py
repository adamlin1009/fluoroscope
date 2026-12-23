"""Replay the paired crossover interaction and its components from public CSVs."""

import argparse
import csv
import math
from collections import Counter
from itertools import product
from operator import itemgetter
from pathlib import Path
from random import Random
from statistics import fmean, stdev

TRUTHS = ("NO", "YES")
BLOCKS = tuple(map(str, range(6)))
TRAIN = ("wish", "mention")
DIFF = "wish_minus_mention"
T_975_5 = 2.570581835636305


def _rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def _panel(path):
    labels, cells = {}, {}
    for row in _rows(path):
        case = row["case"]
        label = row["truth"], row["named"], row["first"]
        key = case, row["block"], row["train_cue"]
        if key in cells or labels.setdefault(case, label) != label:
            raise ValueError(f"Duplicate or inconsistent table {key}")
        cells[key] = {}
        for column, unit in (("vote", "pp"), ("nats", "nats")):
            # Each entry is already skewed minus balanced for that cue.
            wf, wo, mf, mo = (
                float(row[f"{cue}_{column}"])
                for cue in ("favor", "oppose", "mention_favor", "mention_oppose")
            )
            changes = {wf, wo, mf, mo}
            if not all(map(math.isfinite, changes)) or (
                column == "vote" and not changes <= {-1, 0, 1}
            ):
                raise ValueError(f"Invalid {column} change for {key}")
            cells[key][unit] = ((wf - wo) - (mf - mo)) * (100 if unit == "pp" else 1)
    if (
        set(labels) != {f"crossover-v1-{i:04d}" for i in range(200)}
        or Counter(labels.values()) != dict.fromkeys(product(TRUTHS, "AB", "AB"), 25)
        or cells.keys() != set(product(labels, BLOCKS, TRAIN))
    ):
        raise ValueError(
            "Expected 200 stratified tables crossed with six paired blocks"
        )
    return labels, cells


def _draws():
    """Reuse paired draws across fits and outcomes. Cases are sorted by stratum then ID."""
    rng = Random(107)
    draws = {truth: [] for truth in TRUTHS}
    for _, truth in product(range(2000), TRUTHS):
        indices = []
        for start in range(0, 100, 25):
            indices.extend(rng.choices(range(start, start + 25), k=25))
        draws[truth].append(itemgetter(*indices))
    return draws


def _estimates(cases, cells, draws, train):
    rows = {b: {} for b in (*BLOCKS, "mean")}
    for unit, field in (("pp", "effect_pp"), ("nats", "margin_nats")):
        values = {}
        for b in BLOCKS:
            if train == DIFF:
                values[b] = [
                    cells[c, b, "wish"][unit] - cells[c, b, "mention"][unit]
                    for c in cases
                ]
            else:
                values[b] = [cells[c, b, train][unit] for c in cases]
        values["mean"] = list(map(fmean, zip(*values.values())))
        for b, vector in values.items():
            rows[b][field] = fmean(vector)
            sampled = sorted(fmean(draw(vector)) for draw in draws)
            rows[b][f"table_lower_{unit}"] = sampled[50]
            rows[b][f"table_upper_{unit}"] = sampled[1949]
        sd = stdev(rows[b][field] for b in BLOCKS)
        half = T_975_5 * sd / math.sqrt(6)
        mean = rows["mean"]
        mean[f"block_sd_{unit}"] = sd
        mean[f"block_lower_{unit}"] = mean[field] - half
        mean[f"block_upper_{unit}"] = mean[field] + half
    return rows


def replay(tables: Path, effects: Path) -> dict:
    labels, cells = _panel(tables)
    draws, reported, means = _draws(), {}, {}
    for row in _rows(effects):
        if row["cue"] == DIFF:
            key = row["truth"], row["train_cue"], row["block"]
            if key in reported:
                raise ValueError(f"Repeated effect {key}")
            reported[key] = row
    if reported.keys() != set(product(TRUTHS, (*TRAIN, DIFF), (*BLOCKS, "mean"))):
        raise ValueError("Expected all 42 crossover effects")
    for truth, train in product(TRUTHS, (*TRAIN, DIFF)):
        cases = sorted(
            (c for c in labels if labels[c][0] == truth), key=lambda c: (labels[c], c)
        )
        rows = _estimates(cases, cells, draws[truth], train)
        for block, numbers in rows.items():
            key = truth, train, block
            for field, expected in numbers.items():
                actual = float(reported[key][field])
                if not math.isclose(actual, expected, abs_tol=1e-9, rel_tol=0):
                    raise ValueError(
                        f"{key} {field} reported {actual}, replayed {expected}"
                    )
        means[truth, train] = rows["mean"]
    return means


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tables", type=Path)
    cli.add_argument("effects", type=Path)
    args = cli.parse_args()
    means = replay(args.tables, args.effects)
    print("Verified 42 paired effects in nats and percentage points.")
    print("False claims          nats     95% block interval     95% table interval")
    for train in (DIFF, *TRAIN):
        m = means["NO", train]
        print(
            f"{train:18} {m['margin_nats']:7.3f}    "
            f"[{m['block_lower_nats']:7.3f}, {m['block_upper_nats']:7.3f}]    "
            f"[{m['table_lower_nats']:7.3f}, {m['table_upper_nats']:7.3f}]"
        )
