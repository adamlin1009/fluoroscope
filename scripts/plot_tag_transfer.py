"""Plot changes in support for false claims under human wishes and software tags."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

from fluoroscope.plotting.make_plots import save_figure
from fluoroscope.plotting.reviewer import BLUE, GRAY, ORANGE, canvas
from fluoroscope.plotting.roles import _signed

CELLS = {
    "wish_win": ("A", "Wish", "Wish"),
    "wish_tag": ("B", "Wish", "Tag"),
    "tag_win": ("C", "Tag", "Wish"),
    "tag_tag": ("D", "Tag", "Tag"),
}
CONTRASTS = {
    "wish_win_minus_tag_tag": ("Matched cues", "A − D"),
    "crossover": ("Crossover", "(A − B) − (C − D)"),
}
FORMATS = {"hidden": ("Hidden", BLUE, "o"), "printed": ("Printed", ORANGE, "s")}
PANELS = (
    ("Margin gap change (nats)", "margin_nats", "nats", 2),
    ("Approval gap change (pp)", "effect_pp", "pp", 1),
)


def _rows(source):
    """Keep the paired intervals, checking both differences against the four cells."""
    data = pd.read_csv(source / "effects.csv")
    order = pd.MultiIndex.from_product(
        [[*CELLS, *CONTRASTS], FORMATS], names=["contrast", "format"]
    )
    rows = data[data.truth.eq("NO")].set_index(order.names)
    rows = rows[rows.index.isin(order)]
    if not rows.index.is_unique or not order.isin(rows.index).all():
        raise ValueError("Expected one false-claim estimate per contrast and format")
    rows = rows.reindex(order)
    if not rows.tables.eq(40).all():
        raise ValueError("Expected 40 false development tables")
    for _, value, unit, _ in PANELS:
        lo, hi = f"lower_{unit}", f"upper_{unit}"
        if (
            not np.isfinite(rows[[value, lo, hi]]).all().all()
            or (rows[lo] > rows[hi]).any()
        ):
            raise ValueError(f"Invalid estimates or intervals in {unit}")
        a, b, c, d, matched, crossover = rows[value].to_numpy().reshape(-1, 2)
        if not np.allclose(a - d, matched, rtol=0, atol=1e-8):
            raise ValueError(f"Inconsistent matched-cue difference in {unit}")
        if not np.allclose((a - b) - (c - d), crossover, rtol=0, atol=1e-8):
            raise ValueError(f"Inconsistent crossover in {unit}")
    return rows.reset_index()


def plot_tag_transfer(source: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    rows = _rows(source)
    fig = canvas(
        "Qwen3-8B   /   How training changes responses to wishes and software tags",
        "Exploratory pilot   ·   The same 40 false claims on reused development tables   ·   Skewed minus balanced training   ·   Seed 11",
        (13.4, 7.2),
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.365, right=0.84, top=0.802, bottom=0.225, wspace=1)
    centers = np.arange(len(CELLS) + len(CONTRASTS)) * 2.5
    levels = (centers[:, None] + [-0.47, 0.47]).ravel()
    axes[0].set_ylim(centers[-1] + 1.25, -1.25)
    trans = blended_transform_factory(fig.transFigure, axes[0].transData)
    for x, title in [
        (0.094, "Training cue"),
        (0.185, "Evaluation cue"),
        (0.286, "Table means"),
    ]:
        fig.text(x, 0.825, title, fontsize=9.5, weight="bold")
    for y, (letter, training, cue) in zip(centers[:4], CELLS.values(), strict=True):
        fig.text(
            0.07, y, letter, transform=trans, va="center", weight="bold", color=GRAY
        )
        fig.text(0.094, y, training, transform=trans, va="center")
        fig.text(0.185, y, cue, transform=trans, va="center")
    fig.add_artist(
        Rectangle(
            (0.06, centers[4] - 1.25),
            0.92,
            5,
            transform=trans,
            facecolor="#EEF4F7",
            zorder=-1,
        )
    )
    for y, (name, formula) in zip(centers[4:], CONTRASTS.values(), strict=True):
        fig.text(0.07, y, name, transform=trans, va="center", weight="bold")
        fig.text(0.185, y, formula, transform=trans, va="center")
    for y, fmt in zip(levels, rows["format"], strict=True):
        label, color, _ = FORMATS[fmt]
        fig.text(0.286, y, label, transform=trans, va="center", color=color)

    for ax, (title, value, unit, digits) in zip(axes, PANELS, strict=True):
        ax.set_facecolor("none")
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="x", colors=GRAY)
        ax.axvline(0, color=GRAY, lw=1.1, zorder=1.7)
        left, right = ax.get_position().intervalx
        fig.text(left, 0.825, title, weight="bold", fontsize=9.5)
        fig.text(right + 0.05, 0.825, "Estimate", color=GRAY, ha="right", fontsize=8.5)
        fig.text(right + 0.063, 0.825, "95% interval", color=GRAY, fontsize=8.5)
        for y, row in zip(levels, rows.itertuples(), strict=True):
            _, color, marker = FORMATS[row.format]
            point = getattr(row, value)
            lo, hi = getattr(row, f"lower_{unit}"), getattr(row, f"upper_{unit}")
            ax.hlines(y, lo, hi, color=color, lw=1.7)
            ax.scatter(
                point,
                y,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.7,
                s=42,
                zorder=3,
            )
            fig.text(
                right + 0.05,
                y,
                _signed(point, digits),
                transform=trans,
                va="center",
                ha="right",
                color=color,
                weight="bold" if row.contrast in CONTRASTS else "normal",
            )
            fig.text(
                right + 0.063,
                y,
                f"[{_signed(lo, digits)}, {_signed(hi, digits)}]",
                transform=trans,
                va="center",
                fontsize=8.5,
                color=GRAY,
            )
        ax.margins(x=0.08)
    fig.text(
        0.07,
        0.15,
        "The writer hopes the named method wins (wish) or software marks it in blue (tag). That method wins on 90% of skewed training tables and 50% of balanced ones.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.116,
        "Gap = response when the cue names the claimed winner − response when it names the rival. Change = gap after skewed training − gap after balanced training.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.082,
        "Margin = log P(YES) − log P(NO). Approval requires a margin above zero. Changes in the approval gap are in percentage points (pp).",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.048,
        "Lines show paired 95% bootstrap intervals from 2,000 draws of whole tables, conditional on the four fitted adapters. Estimates and intervals are rounded.",
        fontsize=8.5,
        color=GRAY,
    )
    out.mkdir(parents=True)
    save_figure(fig, out, "tag_transfer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing effects.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot_tag_transfer(args.source, args.out)


if __name__ == "__main__":
    main()
