"""Plot the four matched R5 contrasts and their equal-weight development mean."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from .make_plots import save_figure
from .reviewer import BLUE, GRAY, INK, ORANGE, canvas, model_name

WORDINGS = {"win": (BLUE, "o", -0.175), "lose": (ORANGE, "D", 0.175)}
PANELS = (
    ("A    Score gap change (nats)", "margin_nats", "nats", 2),
    ("B    Approval gap change (percentage points)", "effect_pp", "pp", 1),
)


def _rows(source, pairs):
    """Verify saved cell and mean estimates against the underlying arm gaps."""
    effects = pd.read_csv(source / "effects.csv")
    metrics = pd.read_csv(source / "metrics.csv")
    arms = (
        metrics[metrics.truth.eq("NO")]
        .set_index(["variant", "pair", "seed", "arm"])
        .sort_index()
    )
    data = effects[effects.truth.eq("NO") & effects.variant.isin(WORDINGS)]
    if (
        not arms.index.is_unique
        or not data.tables.eq(40).all()
        or not arms.tables.eq(40).all()
    ):
        raise ValueError("Expected unique arms scored on 40 false development tables")
    groups = {}
    for name in WORDINGS:
        entries = data[data.variant.eq(name)]
        cells = entries[entries.scope.eq("cell")].set_index(["pair", "seed"])
        summary = entries[entries.scope.eq("mean")]
        if set(cells.index) != set(pairs) or len(cells) != 4 or len(summary) != 1:
            raise ValueError(f"Expected four contrasts and one mean for {name}")
        ordered = pd.concat([cells.loc[pairs], summary], ignore_index=True)
        for _, value, unit, _ in PANELS:
            gaps = arms.loc[name, f"gap_{unit}"].unstack("arm").loc[pairs]
            delta = gaps.skewed - gaps.balanced
            endpoints = ordered[[f"lower_{unit}", f"upper_{unit}"]]
            if not np.isfinite(endpoints).all().all() or not np.allclose(
                ordered[value], [*delta, delta.mean()], atol=1e-8, rtol=0
            ):
                raise ValueError(f"Invalid estimates for {name} in {unit}")
        groups[name] = ordered
    return groups


def plot_replication(source: Path, out: Path):
    plan = json.loads((source / "plan.json").read_text())
    if plan["study"] != "R5" or plan["split"] != "dev":
        raise ValueError("Expected an R5 development report")
    pairs = list(product(sorted(map(int, plan["assignment_seeds"])), plan["seeds"]))
    groups = _rows(source, pairs)
    fig = canvas(
        f"{model_name(plan)}   /   Preference cues and false claims",
        f"Development   ·   40 false claims   ·   Means hidden   ·   Step {plan['steps']['final']}   ·   Skewed minus balanced training",
        (10.6, 5.65),
    )
    a, b = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.217, right=0.905, top=0.767, bottom=0.212, wspace=0.35)
    positions = np.array([0, 1, 2.15, 3.15, 4.4])
    a.set_yticks(
        positions,
        [f"Pair {p}   ·   Seed {s}" for p, s in pairs] + ["Equal-weight mean"],
    )
    a.get_yticklabels()[-1].set_weight("bold")
    a.set_ylim(5, -0.6)
    fig.text(
        0.197,
        0.794,
        "Assignment × seed",
        va="baseline",
        ha="right",
        weight="bold",
        transform=fig.transFigure,
        fontsize=9,
    )
    for ax, (title, value, unit, digits) in zip((a, b), PANELS, strict=True):
        ax.set_title(title, loc="left", weight="bold", pad=11)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", colors=INK, labelsize=9, pad=10)
        ax.tick_params(axis="x", colors=GRAY)
        ax.axvline(0, color=GRAY, lw=1.1, zorder=1.7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        for label, (color, marker, offset) in WORDINGS.items():
            rows = groups[label]
            y = positions + offset
            ax.hlines(
                y, rows[f"lower_{unit}"], rows[f"upper_{unit}"], color=color, lw=1.55
            )
            ax.scatter(
                rows[value],
                y,
                s=[35, 35, 35, 35, 52],
                color=color,
                marker=marker,
                label=f"“{label}”",
                edgecolor="white",
                linewidth=0.65,
                zorder=3,
            )
            for i, (level, point) in enumerate(zip(y, rows[value], strict=True)):
                ax.text(
                    1.176,
                    level,
                    f"{point:+.{digits}f}".replace("-", "−") if point else "0",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    fontsize=8.7,
                    color=color,
                    weight="bold" if i == len(y) - 1 else "normal",
                )
        ax.margins(x=0.06)
    # A single continuous band identifies the shared-table mean across both panels.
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
    for ax in (a, b):
        ax.set_facecolor("none")
    fig.legend(
        *a.get_legend_handles_labels(),
        frameon=False,
        loc="center right",
        bbox_to_anchor=(0.971, 0.925),
        ncol=2,
        columnspacing=1,
        fontsize=10,
        handletextpad=0.25,
    )
    fig.text(
        0.07,
        0.103,
        "Gap = response to the claimed letter − response to the other letter, even for “lose”. Positive values indicate a larger signed gap after skewed training.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.062,
        "Score = log P(YES) − log P(NO). Lines show paired 95% bootstrap intervals over tables, conditional on the eight fitted adapters.",
        color=GRAY,
        fontsize=8.5,
    )
    save_figure(fig, out, "replication")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot_replication(args.source, args.out)


if __name__ == "__main__":
    main()
