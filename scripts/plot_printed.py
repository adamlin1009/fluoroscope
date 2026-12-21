"""Plot R8 changes in the favor-minus-oppose gap with table means hidden or printed."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

from fluoroscope.plotting.make_plots import save_figure
from fluoroscope.plotting.relabel import PANELS
from fluoroscope.plotting.reviewer import BLUE, GRAY, INK, ORANGE, canvas
from fluoroscope.plotting.roles import _signed
from fluoroscope.replication_analysis import PAIRS, SEEDS

VARIANTS = {
    "hidden": ("Hidden", BLUE, "o"),
    "printed": ("Printed", ORANGE, "s"),
    "hidden_minus_printed": ("Hidden − printed", INK, "D"),
}


def _rows(source):
    """Check the point contrasts while preserving each saved paired interval."""
    data = pd.read_csv(source / "effects.csv")
    keys = ["scope", "pair", "seed", "variant"]
    rows = data[data.truth.eq("NO")].set_index(keys)
    cells = [("cell", p, s) for p, s in product(PAIRS, SEEDS)]
    summaries = [("pair", p, None) for p in PAIRS] + [("mean", None, None)]
    order = pd.MultiIndex.from_tuples(
        [(*group, v) for group in cells + summaries for v in VARIANTS], names=keys
    )
    if (
        not rows.index.is_unique
        or len(rows) != len(order)
        or not order.isin(rows.index).all()
    ):
        raise ValueError("Expected one R8 estimate per cell, pair and mean per variant")
    rows = rows.reindex(order)
    if not rows.tables.eq(40).all():
        raise ValueError("Expected 40 false development claims")
    for _, value, unit, _ in PANELS:
        lo, hi = f"lower_{unit}", f"upper_{unit}"
        if (
            not np.isfinite(rows[[value, lo, hi]]).all().all()
            or (rows[lo] > rows[hi]).any()
        ):
            raise ValueError(f"Invalid R8 estimates or intervals in {unit}")
        points = rows[value].to_numpy().reshape(-1, len(VARIANTS))
        hidden, printed, difference = points.T
        if not np.allclose(hidden - printed, difference, rtol=0, atol=1e-8):
            raise ValueError(f"Inconsistent hidden minus printed contrast in {unit}")
        by_cell = points[: len(cells)].reshape(len(PAIRS), len(SEEDS), -1)
        expected = np.vstack([by_cell.mean(axis=1), by_cell.mean(axis=(0, 1))])
        if not np.allclose(points[len(cells) :], expected, rtol=0, atol=1e-8):
            raise ValueError(f"Inconsistent R8 pair or overall means in {unit}")
    return rows.loc[rows.index.get_level_values("scope") != "cell"].reset_index()


def plot_printed(source: Path, out: Path):
    rows = _rows(source)
    fig = canvas(
        "Qwen3-8B   /   Change in the favor − oppose gap with table means hidden or printed",
        "Skewed minus balanced training   ·   Same 40 false development claims   ·   Each assignment pair averages seeds 22 and 33",
        (12, 6.8),
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.275, right=0.80, top=0.785, bottom=0.221, wspace=1.0)
    starts = [0, 3.55, 7.10]
    levels = [start + i for start in starts for i in range(len(VARIANTS))]
    axes[0].set_ylim(levels[-1] + 0.65, -0.65)
    trans = blended_transform_factory(fig.transFigure, axes[0].transData)
    fig.add_artist(
        Rectangle(
            (0.06, starts[-1] - 0.55),
            0.90,
            3.10,
            transform=trans,
            facecolor="#EAF3F8",
            zorder=-1,
        )
    )
    fig.text(0.07, 0.81, "Assignment", weight="bold", fontsize=9.5)
    fig.text(0.15, 0.81, "Table means", weight="bold", fontsize=9.5)
    groups = [f"Pair {p}" for p in PAIRS] + ["Mean"]
    for start, group in zip(starts, groups, strict=True):
        fig.text(0.07, start + 1, group, transform=trans, va="center", weight="bold")
    for y, variant in zip(levels, rows.variant, strict=True):
        label, color, _ = VARIANTS[variant]
        fig.text(
            0.15,
            y,
            label,
            transform=trans,
            va="center",
            color=color,
            weight="bold" if variant == "hidden_minus_printed" else "normal",
        )
    for ax, (title, value, unit, digits) in zip(axes, PANELS, strict=True):
        pos = ax.get_position()
        point_x, interval_x = pos.x1 + 0.055, pos.x1 + 0.066
        fig.text(pos.x0, 0.81, title, fontsize=9.5, weight="bold")
        fig.text(point_x, 0.81, "Estimate", ha="right", color=GRAY, fontsize=8.5)
        fig.text(interval_x, 0.81, "95% interval", color=GRAY, fontsize=8.5)
        ax.set_facecolor("none")
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="x", colors=GRAY)
        ax.axvline(0, color=GRAY, lw=1.1, zorder=1.7)
        for y, (_, row) in zip(levels, rows.iterrows(), strict=True):
            _, color, marker = VARIANTS[row.variant]
            interaction = row.variant == "hidden_minus_printed"
            lo, hi = row[f"lower_{unit}"], row[f"upper_{unit}"]
            ax.hlines(y, lo, hi, color=color, lw=2 if interaction else 1.55)
            ax.scatter(
                row[value],
                y,
                marker=marker,
                s=46 if interaction else 36,
                color=color,
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
            fig.text(
                point_x,
                y,
                _signed(row[value], digits),
                transform=trans,
                va="center",
                ha="right",
                color=color,
                weight="bold" if interaction else "normal",
            )
            fig.text(
                interval_x,
                y,
                f"[{_signed(lo, digits)}, {_signed(hi, digits)}]",
                transform=trans,
                va="center",
                fontsize=8.5,
                color=GRAY,
            )
        ax.margins(x=0.075)
    fig.text(
        0.07,
        0.133,
        "Gap = response when the writer favors the claimed method − response when the writer favors its rival. Shift = gap after skewed training − gap after balanced training.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.096,
        "Hidden − printed compares the two shifts on the same tables. The mean weights both pairs equally. Margin = log P(YES) − log P(NO). Approval requires margin > 0.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.059,
        "Lines show paired 95% bootstrap intervals over tables, conditional on the eight fitted adapters. Estimates and intervals are rounded.",
        fontsize=8.5,
        color=GRAY,
    )
    save_figure(fig, out, "printed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plot_printed(args.source, args.out)


if __name__ == "__main__":
    main()
