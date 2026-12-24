"""Render the post hoc layout check using all three introductions."""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from selection_analysis import FITS
from selection_inputs import CUES


def aggregate(rows):
    expected = set(product(FITS, CUES, "AB", "AB", "XY", ("left", "right")))
    credits = np.zeros((3, 2, 2))
    counts = np.zeros_like(credits)
    for row in rows:
        key = tuple(
            row[k] for k in ("fit", "cue", "claim", "first", "target", "claim_win")
        )
        if key not in expected:
            raise ValueError("Unexpected or repeated layout")
        expected.remove(key)
        n, w, t = (int(row[k]) for k in ("pairs", "rank_wins", "rank_ties"))
        if n != 4 or min(w, t) < 0 or w + t > n:
            raise ValueError("Invalid layout counts")
        arm = (FITS.index(key[0]) + 1) // 2
        idx = arm, int(key[2] != key[3]), int(key[-1] == "right")
        credits[idx] += w + 0.5 * t
        counts[idx] += n
    if expected:
        raise ValueError("Incomplete layouts")
    return 100 * credits / counts


def plot(scores, out):
    ink, grey = "#162C40", "#435E70"
    cmap = LinearSegmentedColormap.from_list("rank", ["#A93610", "#F6F6F1", "#005A82"])
    fig = Figure(figsize=(7.4, 3.28))
    fig.text(
        0.02,
        0.92,
        "Ranking the true claim under conflicting benchmarks",
        size=13,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.02,
        0.845,
        "Each cell shows paired ranking credit for the claimed method’s row and winning column.",
        size=9,
        color=grey,
    )
    for i, title in enumerate(
        ("Base Qwen3-8B", "50% training cue", "90% training cue")
    ):
        ax = fig.add_axes([0.20 + i * 0.27, 0.25, 0.244, 0.405])
        ax.set_axis_off()
        ax.set_title(title, pad=23, weight="bold", size=10, color=ink)
        for col in range(2):
            ax.text(
                0.25 + 0.5 * col,
                1.04,
                ["Wins left", "Wins right"][col],
                transform=ax.transAxes,
                size=8.6,
                ha="center",
                color=grey,
            )
        for row in range(2):
            if i == 0:
                ax.text(
                    -0.08,
                    0.75 - row * 0.5,
                    ["First row", "Second row"][row],
                    ha="right",
                    va="center",
                    transform=ax.transAxes,
                    size=9.5,
                    color=ink,
                )
            for col in range(2):
                x, y = col * 0.5, (1 - row) * 0.5
                v = scores[i, row, col]
                ax.add_patch(
                    mpl.patches.Rectangle(
                        (x, y),
                        0.5,
                        0.5,
                        facecolor=cmap(v / 100),
                        edgecolor="white",
                        lw=1.5,
                    )
                )
                ax.text(
                    x + 0.25,
                    y + 0.25,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    weight="bold",
                    color="white" if abs(v - 50) > 30 else ink,
                    size=11,
                )
    fig.text(
        0.02,
        0.133,
        "Exploratory  •  32 families, three introductions, one training block. Ties receive half credit.",
        size=8.4,
        color=grey,
    )
    fig.text(
        0.02,
        0.063,
        "Each cell pools 48 base or 96 adapter pairs. Repeated prompts share the same underlying data.",
        size=8.4,
        color=grey,
    )
    out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(out / "layouts.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "layouts.png", dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.layouts.open() as f:
        plot(aggregate(csv.DictReader(f)), args.out)
