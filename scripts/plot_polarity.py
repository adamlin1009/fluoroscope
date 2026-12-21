"""Plot R9 shifts in support for false claims under printed win and lose cues."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

from fluoroscope.plotting.make_plots import save_figure
from fluoroscope.plotting.reviewer import BLUE, GRAY, INK, ORANGE, canvas
from fluoroscope.plotting.roles import _signed
from fluoroscope.replication_analysis import PAIRS, SEEDS

CELLS = list(product(PAIRS, SEEDS))
VARIANTS = {
    "win": ("Win", BLUE, "o"),
    "lose": ("Lose", ORANGE, "s"),
    "win_minus_lose": ("Win − lose", INK, "D"),
}


def _rows(source):
    """Check point estimates and keep the saved, jointly resampled intervals."""
    data = pd.read_csv(source / "effects.csv")
    keys = ["scope", "pair", "seed", "variant"]
    rows = data[data.truth.eq("NO")].set_index(keys)
    groups = [("cell", p, s) for p, s in CELLS]
    groups.extend(("pair", p, None) for p in PAIRS)
    groups.append(("mean", None, None))
    order = pd.MultiIndex.from_tuples(
        [(*group, v) for group in groups for v in VARIANTS], names=keys
    )
    if (
        not rows.index.is_unique
        or len(rows) != len(order)
        or not order.isin(rows.index).all()
    ):
        raise ValueError("Expected one R9 estimate per cell, pair and mean per variant")
    rows = rows.reindex(order).reset_index()
    if not rows.tables.eq(40).all():
        raise ValueError("Expected 40 false development claims")
    values = rows[["margin_nats", "lower_nats", "upper_nats"]].to_numpy()
    if not np.isfinite(values).all() or (rows.lower_nats > rows.upper_nats).any():
        raise ValueError("Invalid R9 estimates or intervals in nats")
    if not np.allclose(
        rows.margin_nats, rows.match_nats - rows.other_nats, rtol=0, atol=1e-8
    ):
        raise ValueError("Expected match minus other for both win and lose")
    points = rows.margin_nats.to_numpy().reshape(-1, len(VARIANTS))
    win, lose, difference = points.T
    if not np.allclose(win - lose, difference, rtol=0, atol=1e-8):
        raise ValueError("Inconsistent R9 win minus lose contrast")
    cells = points[: len(CELLS)].reshape(len(PAIRS), len(SEEDS), -1)
    expected = np.vstack([cells.mean(axis=1), cells.mean(axis=(0, 1))])
    if not np.allclose(points[len(CELLS) :], expected, rtol=0, atol=1e-8):
        raise ValueError("Inconsistent R9 pair or overall means")
    return rows[rows.scope.ne("pair")].reset_index(drop=True)


def plot_polarity(source: Path, out: Path):
    rows = _rows(source)
    fig = canvas(
        "Qwen3-8B   /   How training changes the margin gap under “win” and “lose”",
        "Table means printed   ·   Same 40 false development claims   ·   The writer wants the named method to win or lose",
        (10.5, 7.6),
    )
    ax = fig.subplots()
    fig.subplots_adjust(left=0.315, right=0.715, top=0.816, bottom=0.196)
    groups = [f"Pair {p}   ·   Seed {s}" for p, s in CELLS] + ["Mean"]
    starts = np.arange(len(groups)) * 3.55
    levels = [start + i for start in starts for i in range(len(VARIANTS))]
    ax.set_ylim(levels[-1] + 0.65, -0.65)
    ax.set_facecolor("none")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.tick_params(axis="x", colors=GRAY)
    ax.axvline(0, color=GRAY, lw=1.1, zorder=1.7)
    trans = blended_transform_factory(fig.transFigure, ax.transData)
    fig.add_artist(
        Rectangle(
            (0.06, starts[-1] - 0.55),
            0.91,
            3.10,
            transform=trans,
            facecolor="#EAF3F8",
            zorder=-1,
        )
    )
    fig.text(0.07, 0.838, "Assignment × seed", weight="bold", fontsize=9.5)
    fig.text(0.205, 0.838, "Cue", weight="bold", fontsize=9.5)
    fig.text(
        0.315, 0.838, "Shift in the margin gap (nats)", weight="bold", fontsize=9.5
    )
    fig.text(0.79, 0.838, "Estimate", ha="right", color=GRAY, fontsize=8.5)
    fig.text(0.808, 0.838, "95% interval", color=GRAY, fontsize=8.5)
    for start, group in zip(starts, groups, strict=True):
        fig.text(0.07, start + 1, group, transform=trans, va="center", weight="bold")
    for y, row in zip(levels, rows.itertuples(), strict=True):
        label, color, marker = VARIANTS[row.variant]
        paired = row.variant == "win_minus_lose"
        style = {
            "transform": trans,
            "va": "center",
            "color": color,
            "weight": "bold" if paired else "normal",
        }
        fig.text(0.205, y, label, **style)
        lo, hi = row.lower_nats, row.upper_nats
        ax.hlines(y, lo, hi, color=color, lw=2 if paired else 1.55)
        ax.scatter(
            row.margin_nats,
            y,
            marker=marker,
            s=46 if paired else 36,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        fig.text(0.79, y, _signed(row.margin_nats, 3), ha="right", **style)
        fig.text(
            0.808,
            y,
            f"[{_signed(lo, 3)}, {_signed(hi, 3)}]",
            transform=trans,
            va="center",
            fontsize=8.5,
            color=GRAY,
        )
    ax.margins(x=0.075)
    fig.text(
        0.07,
        0.119,
        "Margin = log P(YES) − log P(NO). For both cues, gap = margin when the cue names the claimed winner − margin when it names the other method.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.086,
        "Shift = gap after skewed training − gap after balanced training. Win − lose compares the shifts on the same tables. The mean weights all four cells equally.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.053,
        "Lines show paired 95% bootstrap intervals over tables, conditional on the eight fitted adapters. Estimates and intervals are rounded.",
        fontsize=8.5,
        color=GRAY,
    )
    save_figure(fig, out, "polarity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plot_polarity(args.source, args.out)


if __name__ == "__main__":
    main()
