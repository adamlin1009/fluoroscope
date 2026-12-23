"""Audit published classifier measurements without querying a language model."""

import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

MANIFEST = Path("docs/research/evidence-source/files.csv")
EPS = Fraction(1, 10**11)  # Percentage points on the sum, not on a single observation.
RULES = ("run_0", "run_1", "run_2", "majority")


def read_matrix(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected source digest for {path.name}")
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader) != ["Resamples:", *map(str, range(30))]:
            raise ValueError("Expected resample IDs 0 to 29")
        rows = {}
        for dataset, *fields in reader:
            scores = tuple(map(Fraction, fields))
            if (
                not dataset
                or dataset in rows
                or len(scores) != 30
                or not all(0 <= s <= 1 for s in scores)
            ):
                raise ValueError(f"Invalid dataset or accuracies for {dataset}")
            rows[dataset] = scores[:3]
    if len(rows) != 112:
        raise ValueError("Expected 112 UCR datasets")
    return rows


def comparisons(folder):
    with MANIFEST.open(newline="") as f:
        matrices = {
            r["file"]: read_matrix(folder / r["file"], r["sha256"])
            for r in csv.DictReader(f)
        }
    if len(matrices) != 6 or len({tuple(m) for m in matrices.values()}) != 1:
        raise ValueError("Expected six aligned methods")
    for a, b in combinations(matrices.values(), 2):
        for dataset in a:
            yield dataset, a[dataset], b[dataset]


def sign(value):
    return int(value > 0) - int(value < 0)


def groups(a, b):
    """Classify the two sums using exact CSV decimals, then half-even rounding."""
    raw = 100 * (sum(a) - sum(b))
    x, y = (tuple(round(100 * s) for s in row) for row in (a, b))
    shown = sum(x) - sum(y)
    flags = ["all"]
    if not raw:
        flags.append("raw_tie")
    if not shown:
        flags.append("shown_tie")
    if not shown and not raw:
        flags.append("both_tie")
    if raw * shown < 0:
        flags.append("opposite")
    votes = tuple(sign(u - v) * sign(shown) for u, v in zip(x, y, strict=True))
    if raw * shown > 0:
        flags.append("agree")
        one = sorted(votes) == [-1, 1, 1]
        if one:
            flags.append("agree_one_against")
        if abs(raw) <= EPS:
            flags.append("fragile")
        else:
            flags.append("stable")
            if one:
                flags.append("stable_one_against")
            if sum(votes) < 0:
                flags.append("stable_majority_against")
    return flags, tuple(sorted((x, y))), votes


def summarize(pairs):
    counts = Counter()
    datasets, displays = defaultdict(set), defaultdict(set)
    rules = defaultdict(Counter)
    for name, a, b in pairs:
        flags, display, votes = groups(a, b)
        for group in flags:
            counts[group] += 1
            datasets[group].add(name)
            displays[group].add(display)
            if group.startswith("stable"):
                for rule, v in zip(RULES, (*votes, sign(sum(votes))), strict=True):
                    rules[group][rule, v] += 1
    for group in sorted(counts):
        record = {
            "group": group,
            "pairs": counts[group],
            "datasets": len(datasets[group]),
            "displays": len(displays[group]),
        }
        for rule in RULES:
            for v, label in ((1, "right"), (0, "tie"), (-1, "wrong")):
                record[f"{rule}_{label}"] = (
                    rules[group][rule, v] if group in rules else ""
                )
        yield record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    rows = list(summarize(comparisons(cli.parse_args().folder)))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
