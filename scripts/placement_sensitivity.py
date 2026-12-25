"""Exploratory tie handling and conditional error changes, using saved scores only."""

import argparse
import csv
from pathlib import Path

import numpy as np
from placement_analysis import _effects, _margins, _rates
from replay_placement import DOC, verify


def sensitivity(panel, scores):
    margins, _ = _margins(panel, scores)
    rates = _rates(margins)
    alternate = _rates(np.where(margins == 0, 1, margins))
    for tie in (0, 0.5, 1):
        data = (1 - tie) * rates + tie * alternate
        effect = next(
            r
            for r in _effects(data)
            if r["regime"] == "narrow_minus_wide"
            and r["majority"] == "all"
            and r["metric"] == "overall"
        )
        # Fit × family × gap. All secondary effects pool both training sentences.
        penalty = data[..., 1, 2] - data[..., 0, 2]
        averages = penalty[1:].reshape(6, 2, 2, 144, 2).mean(axis=(1, 3))
        changes = averages[:, 1] - averages[:, 0]
        d = (changes[:, 0] - changes[:, 1]) / 4
        np.testing.assert_allclose(
            d, [effect[f"block_{i}_pp"] for i in range(6)], atol=1e-10
        )
        for label, values in (
            ("narrow", changes[:, 0]),
            ("wide", changes[:, 1]),
            ("pooled", changes.mean(axis=1)),
            ("primary", d),
        ):
            yield {
                "tie_yes_probability": tie,
                "contrast": label,
                "mean_pp": values.mean(),
                "crossed_lo": effect["crossed_lower_pp"] if label == "primary" else "",
                "crossed_hi": effect["crossed_upper_pp"] if label == "primary" else "",
                **{f"block_{i}_pp": v for i, v in enumerate(values)},
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    rows = list(sensitivity(*verify(DOC / "observations")))
    with args.file.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
