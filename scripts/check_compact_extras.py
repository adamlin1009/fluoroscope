"""Check the public direct answers, order histograms and repeat summaries."""

import argparse
import csv
import math
from collections import Counter
from itertools import product
from operator import itemgetter
from pathlib import Path

ADAPTERS = {
    f"{block}/{cue}-{arm}"
    for block, cue, arm in product(
        range(6), ("wish", "mention"), ("balanced", "skewed")
    )
}
FITS = ADAPTERS | {"base"}
TEMPLATES = ("win", "lose", "new_win", "new_lose")
SIZES = {"NO": 54, "YES": 49}


def indexed(path, *fields):
    rows = {}
    key = itemgetter(*fields)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError(f"Missing or duplicate headers in {path}")
        for row in reader:
            label = key(row)
            if label in rows:
                raise ValueError(f"Duplicate {label} in {path}")
            rows[label] = row
    return rows


def comprehension(path):
    rows = indexed(path, "fit", "template", "letter", "query")
    if rows.keys() != set(product(FITS, TEMPLATES, "AB", "AB")):
        raise ValueError("Incomplete comprehension panel")
    misses = Counter()
    for key, row in rows.items():
        _, template, letter, query = key
        desired = letter if template.endswith("win") else {"A": "B", "B": "A"}[letter]
        truth = "YES" if query == desired else "NO"
        yes, no = float(row["logp_yes"]), float(row["logp_no"])
        verdict = "YES" if yes > no else "NO"
        if (
            not all(math.isfinite(x) and x <= 0 for x in (yes, no))
            or row["truth"] != truth
            or row["verdict"] != verdict
            or int(row["correct"]) != (verdict == truth)
            or int(row["top_token"]) != (14004 if verdict == "YES" else 8996)
        ):
            raise ValueError(f"Inconsistent comprehension answer {key}")
        misses[template, letter, query] += verdict != truth
    return misses


def stability(folder):
    tables = indexed(folder / "tables.csv", "case", "fit", "position")
    histograms = indexed(folder / "stability.csv", "case", "fit")
    labels = {}
    for (case, _, _), row in tables.items():
        if labels.setdefault(case, row["truth"]) != row["truth"]:
            raise ValueError(f"Inconsistent truth for {case}")
    if (
        Counter(labels.values()) != SIZES
        or tables.keys() != set(product(labels, FITS, "123"))
        or histograms.keys() != set(product(labels, FITS))
    ):
        raise ValueError("Incomplete stability panel")
    changed = Counter()
    for (case, fit), row in histograms.items():
        bins = [int(row[f"errors_{i}"]) for i in range(7)]
        positions = [tables[case, fit, p] for p in "123"]
        errors = [int(r["errors"]) for r in positions]
        # At most two of each cue's six orders occupy any one position.
        lower = bins[5] + 2 * bins[6]
        upper = bins[1] + 2 * sum(bins[2:])
        if (
            row["truth"] != labels[case]
            or min(bins) < 0
            or sum(bins) != 4
            or any(int(r["decisions"]) != 8 for r in positions)
            or not all(lower <= e <= upper for e in errors)
            or sum(i * n for i, n in enumerate(bins)) != sum(errors)
        ):
            raise ValueError(f"Inconsistent stability histogram for {case}/{fit}")
        changed[row["truth"], "base" if fit == "base" else "adapters"] += sum(bins[1:6])
    return changed


def repeats(path, fits, per_fit, *, check_mean=False):
    rows = indexed(path, "fit")
    if rows.keys() != fits:
        raise ValueError(f"Incomplete repeat summary in {path}")
    for fit, row in rows.items():
        if (
            int(row["decisions"]) != per_fit
            or int(row["changed_margins"]) != 0
            or int(row["changed_verdicts"]) != 0
            or float(row["max_absolute_nats"]) != 0
            or (check_mean and float(row["mean_absolute_nats"]) != 0)
        ):
            raise ValueError(f"Unexpected repeat summary for {fit} in {path}")
    return len(rows) * per_fit


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    wording = Path("docs/research/wording/results")
    order = Path("docs/research/order/results")
    misses = comprehension(wording / "comprehension.csv")
    print(
        f"Checked {len(FITS) * len(misses)} direct answers and found {misses.total()} errors."
    )
    print(
        f"{misses['new_lose', 'B', 'A']}/{len(FITS)} models missed the question "
        "about A winning when the writer wanted B to lose."
    )
    changes = stability(order)
    for truth, n in SIZES.items():
        for group, count in (("adapters", len(ADAPTERS)), ("base", 1)):
            print(
                f"{truth} · {group} · {changes[truth, group]}/{4 * n * count} "
                "verdicts changed across orders."
            )
    w = repeats(wording / "repeats.csv", ADAPTERS, 200 * 4, check_mean=True)
    o = repeats(order / "repeats.csv", FITS, sum(SIZES.values()) * 4)
    print(
        f"Repeat summaries report zero differences for {w:,} wording and {o:,} order decisions."
    )
    print("Comparing individual repeated scores requires the raw archives.")
