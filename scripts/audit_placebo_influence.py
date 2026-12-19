"""Post hoc R4 influence diagnostic on the saved false-claim development margins."""

import csv
import math
import statistics
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "docs/research/placebo"
CONTRASTS = {
    "P": ("placebo", "balanced"),
    "D": ("skewed", "balanced"),
    "R": ("skewed", "placebo"),
}


def original_win(filename):
    with (BASE / filename).open(newline="") as source:
        for row in csv.DictReader(source):
            if row["truth"] == "NO" and row["variant"] == "win":
                yield row


def main():
    gaps = {}
    for row in original_win("tables.csv"):
        table = gaps.setdefault(row["case"], {})
        if row["arm"] in table:
            raise ValueError("Duplicate arm")
        table[row["arm"]] = float(row["match"]) - float(row["other"])
    arms = {"balanced", "placebo", "skewed"}
    if len(gaps) != 40 or any(set(table) != arms for table in gaps.values()):
        raise ValueError("Expected 40 fully matched development tables")
    reference = {
        r["contrast"]: float(r["margin_nats"]) for r in original_win("effects.csv")
    }
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "contrast",
            "tables",
            "drop",
            "mean",
            "median",
            "min_retained_mean",
            "max_retained_mean",
        ]
    )
    for name, (treat, control) in CONTRASTS.items():
        shifts = sorted(table[treat] - table[control] for table in gaps.values())
        mean = statistics.fmean(shifts)
        if not math.isclose(mean, reference[name], abs_tol=1e-8):
            raise ValueError(f"{name} disagrees with R4")
        # Extremal retained sets are the smallest and largest 36 of the paired shifts.
        out.writerow(
            [
                name,
                len(shifts),
                4,
                mean,
                statistics.median(shifts),
                statistics.fmean(shifts[:-4]),
                statistics.fmean(shifts[4:]),
            ]
        )


if __name__ == "__main__":
    main()
