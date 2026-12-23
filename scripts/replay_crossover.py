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
CUES = ("favor", "oppose", "mention_favor", "mention_oppose")
CONTRASTS = {
    **{cue: (cue,) for cue in CUES},
    "wish": CUES[:2],
    "mention": CUES[2:],
    DIFF: CUES,
}
ARMS = ("balanced", "skewed")
T_975_5 = 2.570581835636305


def _rows(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError(f"Missing or duplicate headers in {path}")
        yield from reader


def _panels(path):
    labels, panels = {}, {cue: {} for cue in CONTRASTS}
    for row in _rows(path):
        case = row["case"]
        label = row["truth"], row["named"], row["first"]
        key = case, row["block"], row["train_cue"]
        if key in panels[DIFF] or labels.setdefault(case, label) != label:
            raise ValueError(f"Duplicate or inconsistent table {key}")
        for cells in panels.values():
            cells[key] = {}
        for column, unit in (("vote", "pp"), ("nats", "nats")):
            # Each entry is already skewed minus balanced for that cue.
            changes = {cue: float(row[f"{cue}_{column}"]) for cue in CUES}
            if not all(map(math.isfinite, changes.values())) or (
                column == "vote" and not set(changes.values()) <= {-1, 0, 1}
            ):
                raise ValueError(f"Invalid {column} change for {key}")
            changes["wish"] = changes["favor"] - changes["oppose"]
            changes["mention"] = changes["mention_favor"] - changes["mention_oppose"]
            changes[DIFF] = changes["wish"] - changes["mention"]
            for cue, value in changes.items():
                panels[cue][key][unit] = value * (100 if unit == "pp" else 1)
        for cue in CUES:
            pair = panels[cue][key]
            if pair["pp"] and pair["pp"] * pair["nats"] <= 0:
                raise ValueError(
                    f"Verdict change contradicts score change for {key} {cue}"
                )
    if (
        set(labels) != {f"crossover-v1-{i:04d}" for i in range(200)}
        or Counter(labels.values()) != dict.fromkeys(product(TRUTHS, "AB", "AB"), 25)
        or panels[DIFF].keys() != set(product(labels, BLOCKS, TRAIN))
    ):
        raise ValueError(
            "Expected 200 stratified tables crossed with six paired blocks"
        )
    return labels, panels


def _panel(path):
    """The paired order comparison uses the evaluation interaction alone."""
    labels, panels = _panels(path)
    return labels, panels[DIFF]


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


def _counts(path, labels, panels):
    """Check that absolute levels reproduce changes in the table records."""
    counts = {}
    for row in _rows(path):
        key = itemgetter("truth", "train_cue", "cue", "block", "arm")(row)
        yes, ties, off = (int(row[k]) for k in ("yes", "ties", "off_choice"))
        if (
            key in counts
            or int(row["decisions"]) != 100
            or min(yes, ties, off) < 0
            or yes + ties > 100
            or off > 100
            or not math.isfinite(float(row["margin_nats"]))
        ):
            raise ValueError(f"Duplicate or invalid count {key}")
        counts[key] = row
    if counts.keys() != set(product(TRUTHS, TRAIN, CUES, BLOCKS, ARMS)):
        raise ValueError("Expected 192 crossover count rows")
    for truth, train, cue, block in product(TRUTHS, TRAIN, CUES, BLOCKS):
        key = truth, train, cue, block
        a, b = (counts[*key, arm] for arm in ARMS)
        values = [
            panels[cue][case, block, train]
            for case, label in labels.items()
            if label[0] == truth
        ]
        for field, unit in (("yes", "pp"), ("margin_nats", "nats")):
            change = float(b[field]) - float(a[field])
            expected = fmean(v[unit] for v in values)
            if not math.isclose(change, expected, abs_tol=1e-9, rel_tol=0):
                raise ValueError(f"Inconsistent {field} in counts for {key}")
    return counts


def _total(counts, field, truth, train, cue, block):
    # Ties and off-choice tokens are pooled, never subtracted.
    return sum(
        int(counts[truth, t, c, b, arm][field])
        for t, c, b, arm in product(
            TRAIN if train == DIFF else (train,),
            CONTRASTS[cue],
            BLOCKS if block == "mean" else (block,),
            ARMS,
        )
    )


def replay(tables: Path, effects: Path, *, averaged=False) -> dict:
    labels, panels = _panels(tables)
    counts = (
        None if averaged else _counts(effects.with_name("counts.csv"), labels, panels)
    )
    cues = (DIFF,) if averaged else tuple(CONTRASTS)
    reported, means = {}, {}
    for row in _rows(effects):
        key = row["truth"], row["train_cue"], row["cue"], row["block"]
        if key in reported:
            raise ValueError(f"Repeated effect {key}")
        reported[key] = row
    required = set(product(TRUTHS, (*TRAIN, DIFF), cues, (*BLOCKS, "mean")))
    if reported.keys() != required:
        raise ValueError(f"Expected all {len(required)} crossover effects")
    draws = _draws()
    for truth, train, cue in product(TRUTHS, (*TRAIN, DIFF), cues):
        cases = sorted(
            (c for c in labels if labels[c][0] == truth), key=lambda c: (labels[c], c)
        )
        rows = _estimates(cases, panels[cue], draws[truth], train)
        for block, numbers in rows.items():
            key = truth, train, cue, block
            if counts is not None:
                for field in ("ties", "off_choice"):
                    if int(reported[key][field]) != _total(counts, field, *key):
                        raise ValueError(f"Inconsistent {field} for {key}")
            if block != "mean" and any(
                value
                for field, value in reported[key].items()
                if field.startswith("block_")
            ):
                raise ValueError(f"Unexpected block interval on a single block {key}")
            for field, expected in numbers.items():
                actual = float(reported[key][field])
                if not math.isclose(actual, expected, abs_tol=1e-9, rel_tol=0):
                    raise ValueError(
                        f"{key} {field} reported {actual}, replayed {expected}"
                    )
        if cue == DIFF:
            means[truth, train] = rows["mean"]
    return means


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tables", type=Path)
    cli.add_argument("effects", type=Path)
    cli.add_argument(
        "--averaged", action="store_true", help="Check the 42 six-order contrasts only"
    )
    args = cli.parse_args()
    means = replay(args.tables, args.effects, averaged=args.averaged)
    if args.averaged:
        print("Verified 42 paired effects after averaging orders.")
    else:
        print("Verified 294 paired effects and reconciled 192 crossover count rows.")
    print("False claims          nats     95% block interval     95% table interval")
    for train in (DIFF, *TRAIN):
        m = means["NO", train]
        print(
            f"{train:18} {m['margin_nats']:7.3f}    "
            f"[{m['block_lower_nats']:7.3f}, {m['block_upper_nats']:7.3f}]    "
            f"[{m['table_lower_nats']:7.3f}, {m['table_upper_nats']:7.3f}]"
        )
