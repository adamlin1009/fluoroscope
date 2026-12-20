"""Plot paired R7 label differences and the decomposition of the R6 comparison."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

from fluoroscope.replication_analysis import PAIRS, SEEDS

from .make_plots import save_figure
from .reviewer import BLUE, GRAY, INK, ORANGE, canvas
from .roles import _signed

CELLS = list(product(PAIRS, SEEDS))
SUMMARY = ["A_minus_B", "residual", "original_A_minus_B"]
PANELS = (
    ("Margin (nats)", "margin_nats", "nats", 2),
    ("Approval (percentage points)", "effect_pp", "pp", 1),
)


def _rows(source):
    """Use saved paired intervals. Only the point estimates are additive."""
    data = pd.read_csv(source / "effects.csv")
    false = data[data.truth.eq("NO")]
    cells = false[false.scope.eq("cell") & false.contrast.eq("A_minus_B")].set_index(
        ["pair", "seed"]
    )
    summary = false[false.scope.eq("mean") & false.contrast.isin(SUMMARY)].set_index(
        "contrast"
    )
    if len(cells) != len(CELLS) or set(cells.index) != set(CELLS):
        raise ValueError("Expected four matched R7 cells")
    if (
        len(summary) != len(SUMMARY)
        or set(summary.index) != set(SUMMARY)
        or summary[["pair", "seed"]].notna().any().any()
    ):
        raise ValueError("Expected one mean per R7 decomposition term")
    rows = pd.concat([cells.loc[CELLS], summary.loc[SUMMARY]], ignore_index=True)
    if not rows.tables.eq(40).all():
        raise ValueError("Expected 40 false development claims")
    for _, value, unit, _ in PANELS:
        lo, hi = f"lower_{unit}", f"upper_{unit}"
        if (
            not np.isfinite(rows[[value, lo, hi]]).all().all()
            or (rows[lo] > rows[hi]).any()
        ):
            raise ValueError(f"Invalid R7 estimates or intervals in {unit}")
        paired, residual, original = summary.loc[SUMMARY, value]
        if not np.allclose(
            [paired, original],
            [cells[value].mean(), paired + residual],
            atol=1e-8,
            rtol=0,
        ):
            raise ValueError(f"Inconsistent R7 decomposition in {unit}")
    return rows


def plot_relabel(source: Path, out: Path):
    rows = _rows(source)
    fig = canvas(
        "Qwen3-8B   /   Exchanging A and B on the same 40 false claims",
        "Each paired estimate subtracts the shift for claims about B from the shift for claims about A. Only the labels change within each development prompt.",
        (11.8, 6.15),
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.235, right=0.79, top=0.77, bottom=0.237, wspace=1)
    levels = [0, 1, 2.05, 3.05, 4.35, 5.52, 6.69]
    labels = [f"Pair {p}   ·   Seed {s}" for p, s in CELLS] + [
        "Paired mean A − B",
        "Table residual",
        "Original A − B",
    ]
    colors = [BLUE] * 5 + [ORANGE, INK]
    marks = ["o"] * 4 + ["D", "s", "D"]
    axes[0].set_ylim(7.36, -0.67)
    # Keep the paired mean and its two comparison rows aligned across units.
    trans = blended_transform_factory(fig.transFigure, axes[0].transData)
    fig.add_artist(
        Rectangle(
            (0.06, levels[4] - 0.55),
            0.893,
            1.10,
            transform=trans,
            facecolor="#EAF3F8",
            zorder=-1,
        )
    )
    fig.text(0.07, 0.80, "Assignment × seed", weight="bold", fontsize=9.5)
    for i, (y, label) in enumerate(zip(levels, labels, strict=True)):
        if i >= 5:
            fig.text(
                0.07,
                y,
                "+" if i == 5 else "=",
                transform=trans,
                color=colors[i],
                weight="bold",
                va="center",
                fontsize=12,
            )
        fig.text(
            0.089,
            y,
            label,
            transform=trans,
            va="center",
            weight="bold" if i >= 4 else "normal",
            color=colors[i] if i >= 4 else INK,
        )
    for ax, (title, value, unit, digits) in zip(axes, PANELS, strict=True):
        pos = ax.get_position()
        point_x, interval_x = pos.x1 + 0.054, pos.x1 + 0.065
        fig.text(pos.x0, 0.80, title, fontsize=9.5, weight="bold")
        fig.text(point_x, 0.80, "Estimate", ha="right", color=GRAY, fontsize=8.5)
        fig.text(interval_x, 0.80, "95% interval", color=GRAY, fontsize=8.5)
        ax.set_facecolor("none")
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="x", colors=GRAY)
        ax.axvline(0, color=GRAY, lw=1.1, zorder=1.7)
        for i, y in enumerate(levels):
            row = rows.iloc[i]
            lo, hi = row[f"lower_{unit}"], row[f"upper_{unit}"]
            ax.hlines(y, lo, hi, color=colors[i], lw=1.55 if i < 4 else 2)
            ax.scatter(
                row[value],
                y,
                marker=marks[i],
                s=36 if i < 4 else 55,
                color=colors[i],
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
                color=colors[i],
                weight="bold" if i >= 4 else "normal",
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
        0.139,
        "Gap = response when the writer favors the claimed method − response when the writer favors its rival. Shift = gap after skewed training − gap after balanced training.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.099,
        "The original A and B groups each had 20 different tables. The residual compares those groups (A − B) after averaging both labels per table. Values are rounded.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.059,
        "Margin = log P(YES) − log P(NO). A positive margin means YES. Lines show 95% paired table bootstrap intervals conditional on the eight fitted adapters.",
        fontsize=8.5,
        color=GRAY,
    )
    save_figure(fig, out, "relabel")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plot_relabel(args.source, args.out)


if __name__ == "__main__":
    main()
