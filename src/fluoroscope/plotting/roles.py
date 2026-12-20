"""Plot R6 changes in the response gap on false development claims."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from fluoroscope.replication_analysis import PAIRS, SEEDS

from .make_plots import save_figure
from .reviewer import BLUE, GRAY, INK, ORANGE, canvas

CELLS = list(product(PAIRS, SEEDS))
WORDINGS = {
    "by_over": (
        "“a win by A over B”   (writer prefers the first method)",
        BLUE,
        "o",
        -0.18,
    ),
    "over_by": (
        "“a win over A by B”   (writer prefers the second method)",
        ORANGE,
        "D",
        0.18,
    ),
}
COMBINED = {"mention": "First mention", "desired_winner": "Desired winner"}
PANELS = (
    ("A    Margin gap change (nats)", "margin_nats", "nats", 2),
    ("B    Approval gap change (percentage points)", "effect_pp", "pp", 1),
)
LEVELS = np.array([0, 1, 2.15, 3.15, 4.4, 5.55, 6.4])


def _rows(source):
    """Order saved estimates and retain the jointly resampled intervals."""
    data = pd.read_csv(source / "effects.csv")
    false = data[data.truth.eq("NO")]
    cells = (
        false[false.scope.eq("cell") & false.variant.isin(WORDINGS)]
        .set_index(["variant", "pair", "seed"])
        .sort_index()
    )
    means = false[
        false.scope.eq("mean") & false.variant.isin([*WORDINGS, *COMBINED])
    ].set_index("variant")
    if (
        not cells.index.is_unique
        or set(cells.index) != set(product(WORDINGS, PAIRS, SEEDS))
        or not means.index.is_unique
        or set(means.index) != set(WORDINGS) | set(COMBINED)
    ):
        raise ValueError("Expected four matched R6 cells per wording and four means")
    rows = pd.concat([cells, means], ignore_index=True)
    if not rows.tables.eq(40).all():
        raise ValueError("Expected 40 false development claims throughout")
    for _, value, unit, _ in PANELS:
        lo, hi = f"lower_{unit}", f"upper_{unit}"
        if (
            not np.isfinite(rows[[value, lo, hi]]).all().all()
            or (rows[lo] > rows[hi]).any()
        ):
            raise ValueError(f"Invalid R6 estimates or intervals in {unit}")
        a = cells.loc["by_over", value].mean()
        b = cells.loc["over_by", value].mean()
        order = ["by_over", "over_by", "mention", "desired_winner"]
        expected = [a, b, (a + b) / 2, (a - b) / 2]
        if not np.allclose(means.loc[order, value], expected, atol=1e-8, rtol=0):
            raise ValueError(f"Inconsistent R6 means in {unit}")
    for name, (label, color, marker, offset) in WORDINGS.items():
        series = pd.concat(
            [cells.loc[name].loc[CELLS], means.loc[[name]]], ignore_index=True
        )
        yield series, LEVELS[:5] + offset, color, marker, label
    yield means.loc[list(COMBINED)], LEVELS[5:], INK, "s", None


def _signed(value, digits):
    """Preserve the direction of small shifts without printing a signed zero."""
    if not value:
        return "0"
    fmt = f"+.{digits}f" if round(value, digits) else "+.1g"
    return format(value, fmt).replace("-", "−")


def plot_roles(source: Path, out: Path):
    groups = list(_rows(source))
    fig = canvas(
        "Qwen3-8B   /   First mention and the writer’s desired winner",
        "40 false development claims   ·   Table means hidden   ·   Skewed minus balanced training (preferred method wins 90% vs 50%)",
        (10.8, 7.2),
    )
    a, b = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.217, right=0.905, top=0.739, bottom=0.207, wspace=0.35)
    labels = [f"Pair {pair}   ·   Seed {seed}" for pair, seed in CELLS]
    a.set_yticks(LEVELS, [*labels, "Equal-weight mean", *COMBINED.values()])
    a.set_ylim(7, -0.6)
    for tick in a.get_yticklabels()[4:]:
        tick.set_weight("bold")
    fig.text(0.197, 0.761, "Assignment × seed", ha="right", weight="bold")
    for ax, (title, value, unit, digits) in zip((a, b), PANELS, strict=True):
        ax.set_title(title, loc="left", weight="bold", pad=11)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", colors=INK, labelsize=9, pad=10)
        ax.tick_params(axis="x", colors=GRAY)
        ax.axvline(0, color=GRAY, lw=1.1, zorder=1.7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        for rows, y, color, marker, label in groups:
            ax.hlines(
                y, rows[f"lower_{unit}"], rows[f"upper_{unit}"], color=color, lw=1.55
            )
            ax.scatter(
                rows[value],
                y,
                s=np.where(y > 4, 52, 35),
                color=color,
                marker=marker,
                label=label,
                edgecolor="white",
                linewidth=0.65,
                zorder=3,
            )
            for level, point in zip(y, rows[value], strict=True):
                ax.text(
                    1.176,
                    level,
                    _signed(point, digits),
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    fontsize=8.7,
                    color=color,
                    weight="bold" if level > 4 else "normal",
                )
        ax.margins(x=0.065)
        ax.set_facecolor("none")
    y0, y1 = fig.transFigure.inverted().transform(
        a.transData.transform([(0, 4.95), (0, 3.85)])
    )[:, 1]
    fig.add_artist(
        Rectangle(
            (0.06, y0),
            0.912,
            y1 - y0,
            facecolor="#EEF4F7",
            transform=fig.transFigure,
            zorder=-1,
        )
    )
    fig.legend(
        *a.get_legend_handles_labels(),
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.054, 0.84),
        ncol=2,
        columnspacing=2.5,
        fontsize=9.5,
        handletextpad=0.25,
    )
    fig.text(
        0.07,
        0.122,
        "Both name orders were tested. Gap = response with the claimed winner named first in the wish − response with the other method named first.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.089,
        "First mention averages the two shifts. Desired winner reverses the sign for “over A by B” before averaging.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.056,
        "Margin = log P(YES) − log P(NO). Approval requires margin > 0. Lines show paired 95% bootstrap intervals over tables, conditional on the eight R5 adapters.",
        fontsize=8.5,
        color=GRAY,
    )
    save_figure(fig, out, "roles")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot_roles(args.source, args.out)


if __name__ == "__main__":
    main()
