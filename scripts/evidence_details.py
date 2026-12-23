"""Describe both cue directions and tie sensitivity after the planned audit."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean

CUE = {"favor": "claimed", "oppose": "rival", "neutral": "neutral"}
BLOCKS = range(6)


def describe(rows):
    # Each block has two training sentences × 105 cases per cue and arm.
    groups = defaultdict(list)
    close = 0
    for row in rows:
        no, yes = float(row["false_nats"]), float(row["true_nats"])
        close += 0 < abs(yes - no) <= 1e-5
        if row["fit"] == "base":
            continue
        block, fit = row["fit"].split("/")
        cue = CUE[row["cue"].removeprefix("mention_")]
        groups[int(block), fit.split("-")[1], cue].append((no, yes))
    if len(groups) != 36 or any(
        len(v) != (210 if k[2] == "neutral" else 420) for k, v in groups.items()
    ):
        raise ValueError("Expected all six matched blocks and both training sentences")

    print("Additional near ties across all models", close)
    for label, score in [
        ("Rank", lambda n, y: (y > n) + 0.5 * (y == n)),
        (
            "Rank within tolerance",
            lambda n, y: 0.5 if abs(y - n) <= 1e-5 else float(y > n),
        ),
        *[
            (
                f"False approval, tie YES weight {w}",
                lambda n, y, w=w: (n > 0) + w * (n == 0),
            )
            for w in (0, 0.5, 1)
        ],
        *[
            (
                f"True rejection, tie YES weight {w}",
                lambda n, y, w=w: (y < 0) + (1 - w) * (y == 0),
            )
            for w in (0, 0.5, 1)
        ],
    ]:
        print(label)
        differences = {}
        for cue in ("claimed", "rival", "neutral"):
            counts = [
                [sum(score(*p) for p in groups[b, a, cue]) for b in BLOCKS]
                for a in ("balanced", "skewed")
            ]
            lo, hi = counts
            size = len(groups[0, "balanced", cue])
            diff = [100 * (h - l) / size for h, l in zip(hi, lo, strict=True)]
            differences[cue] = diff
            print(
                cue,
                sum(lo),
                sum(hi),
                "of",
                size * 6,
                "change pp, min, max",
                fmean(diff),
                min(diff),
                max(diff),
            )
        adjusted = [
            (c + r) / 2 - n for c, r, n in zip(*differences.values(), strict=True)
        ]
        print(
            "Named minus neutral, pp, min, max",
            fmean(adjusted),
            min(adjusted),
            max(adjusted),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pairs", type=Path)
    with cli.parse_args().pairs.open(newline="") as f:
        describe(csv.DictReader(f))
