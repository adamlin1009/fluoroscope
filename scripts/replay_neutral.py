"""Reproduce the public hidden false-claim contrasts from paired table differences."""

import argparse
import csv
import math
from itertools import product
from operator import itemgetter
from pathlib import Path
from random import Random

SEEDS = {"22": ("22",), "33": ("33",), "mean": ("22", "33")}
BASE = {
    "favor": ("favor", None),
    "oppose": ("oppose", None),
    "neutral": ("neutral", None),
    "gap": ("favor", "oppose"),
}
ADJUSTED = {
    "favor_minus_neutral": ("favor", "neutral"),
    "oppose_minus_neutral": ("oppose", "neutral"),
}


def _read(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"Duplicate column in {path}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Invalid row in {path}")
            yield row


def _draws(rows):
    groups = {key: [] for key in product("AB", repeat=2)}
    seen = set()
    for i, row in enumerate(rows):
        key = row["named"], row["first"]
        case = row["case"]
        if not case or case in seen or key not in groups:
            raise ValueError(f"Invalid or repeated table {case}")
        seen.add(case)
        groups[key].append(i)
    if any(len(group) != 50 for group in groups.values()):
        raise ValueError("Expected 50 false tables per stratum")

    rng = Random(107)
    for _ in range(2000):
        indices = [i for group in groups.values() for i in rng.choices(group, k=50)]
        yield itemgetter(*indices)
        # The assignment bootstrap also sampled four true-claim strata each time.
        for _ in range(200):
            rng.random()


def _interval(values, draws, scale):
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite table contrast")
    samples = sorted(math.fsum(draw(values)) for draw in draws)
    return [
        v * scale / len(values) for v in (math.fsum(values), samples[50], samples[1949])
    ]


def verify(tables: Path, assignment: Path, neutral: Path) -> None:
    """Check all 18 estimates and their paired 95% intervals on both scales."""
    rows = sorted(_read(tables), key=itemgetter("case"))
    draws = list(_draws(rows))
    for path, cues in ((assignment, BASE), (neutral, ADJUSTED)):
        pending = set(product(SEEDS, cues))
        for row in _read(path):
            if (row["pair"], row["truth"], row["format"]) != (
                "contrast",
                "NO",
                "hidden",
            ):
                continue
            key = row["seed"], row["cue"]
            if key not in pending:
                raise ValueError(f"Unexpected or repeated estimate {key} in {path}")
            pending.remove(key)
            seeds = SEEDS[row["seed"]]
            left, right = cues[row["cue"]]
            for metric, scale, fields in (
                ("vote", 100, ("effect_pp", "lower_pp", "upper_pp")),
                ("nats", 1, ("margin_nats", "lower_nats", "upper_nats")),
            ):
                values = [
                    math.fsum(
                        float(t[f"{left}_{s}_{metric}"])
                        - (float(t[f"{right}_{s}_{metric}"]) if right else 0)
                        for s in seeds
                    )
                    / len(seeds)
                    for t in rows
                ]
                estimates = _interval(values, draws, scale)
                for field, expected in zip(fields, estimates, strict=True):
                    if not math.isclose(
                        float(row[field]), expected, rel_tol=0, abs_tol=1e-10
                    ):
                        raise ValueError(f"{path} {key} {field} mismatch")
        if pending:
            raise ValueError(f"Missing estimates in {path}: {sorted(pending)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tables", "assignment", "neutral"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    verify(args.tables, args.assignment, args.neutral)
    print("Verified 18 paired contrasts and their intervals on both scales.")
