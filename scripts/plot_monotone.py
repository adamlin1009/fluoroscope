"""Render the primary comparison, the information limit and the cost tradeoff."""

import argparse
from pathlib import Path

import numpy as np
from audit_graphics import (
    INK,
    MEAS,
    MUTED,
    SYN,
    axes,
    export,
    heading,
    number,
    page,
    point,
    read,
    style,
)

LABELS = {
    "unrestricted": "All 32,768 rules",
    "scrambled": "81 scrambled rules",
    "single": "Pick one judge",
    "six": "One judge or majority",
    "ridge": "Ridge vote",
    "majority": "Ordinary majority",
    "ranked": "Prior top judge",
    "normalized": "Mean standardized score",
}


def forest(root, out):
    fig = page(
        "Does a monotone voting rule improve agreement?",
        "Monotone vote minus each alternative after 25 labels. A positive value favors the monotone vote.",
        "Paired 95% intervals resample 1,142 prompts, holding the pilot and all 462 teams fixed. Both tasks use the same fitted rules.",
        h=5.95,
    )
    heading(fig, 0.036, 0.803, "Alternative")
    for j, (data, name, x, limits) in enumerate(
        (
            ("results", "Pairwise agreement", 0.269, (-0.85, 2.55)),
            ("tournament", "Best of four", 0.637, (-1.35, 4.85)),
        )
    ):
        rows = {r["reference"]: r for r in read(root / data / "intervals.csv")}
        ax = fig.add_axes([x, 0.19, 0.277, 0.59])
        axes(ax, label="Percentage points")
        heading(fig, x, 0.803, name)
        ax.set_xlim(*limits)
        ax.set_xticks([-0.5, 0, 0.5, 1, 1.5, 2, 2.5] if j == 0 else [-1, 0, 1, 2, 3, 4])
        ax.set_ylim(-0.52, 7.52)
        for k, (key, title) in enumerate(LABELS.items()):
            y = 7 - k
            color = MEAS if k < 2 else (SYN if k == 2 else INK)
            if k in (0, 2):
                ax.axhspan(
                    y - 0.45,
                    y + 0.45,
                    color=("#EDF6FA" if k == 0 else "#FFF1E9"),
                    lw=0,
                    zorder=0,
                )
            value, _, _ = point(ax, y, rows[key], color, marker="D" if k == 0 else "o")
            ax.text(
                1.06,
                y,
                number(value),
                va="center",
                color=color,
                weight="bold" if k in (0, 2) else "normal",
                transform=ax.get_yaxis_transform(),
                fontsize=9.5,
            )
            if j == 0:
                ax.text(
                    (0.036 - x) / 0.277,
                    y,
                    title,
                    transform=ax.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    color=color,
                    weight="bold" if k in (0, 2) else "normal",
                    fontsize=10,
                )
    export(fig, out, "comparison")


def insight(root, out):
    ceilings = {r["features"]: r for r in read(root / "limits/limits.csv")}
    one = {
        (r["minority_size"], r["monotone"]): float(r["minority_agreement_pct"])
        for r in read(root / "limits/one_vote.csv")
        if r["audit_labels_in_pattern"] == "one"
    }
    fig = page(
        "What can a rule learn from a single local win?",
        "When the minority won its only pilot case, the fitted rule sometimes followed that minority on new pairs.",
        "Exploratory. Left panel weights new pairs by their frequency. Right panel gives each local rule access to the evaluation answers.",
        h=5.45,
    )
    heading(fig, 0.036, 0.77, "A    When the minority wins its only label")
    heading(fig, 0.535, 0.77, "B    Fitted rule and hindsight ceilings")
    ax = fig.add_axes([0.072, 0.234, 0.362, 0.456])
    axes(ax, label="Minority agreement on new pairs (%)", zero=False)
    ax.axvline(50, color=MUTED, lw=1, ls="--", zorder=1)
    ax.set_xlim(20, 80)
    ax.set_xticks([20, 35, 50, 65, 80])
    ax.set_ylim(-0.6, 1.85)
    for j, (k, label) in enumerate(
        (("one", "One dissenter"), ("two", "Two dissenters"))
    ):
        y = 1 - j
        lo, hi = one[k, "rejected"], one[k, "accepted"]
        ax.plot([lo, hi], [y, y], color="#adc6d0", lw=2.6)
        ax.text(
            0.5,
            y + 0.225,
            label,
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=10,
            bbox={"fc": "white", "ec": "none", "pad": 2},
        )
        for x, c, side, offset in ((lo, SYN, "right", -1.9), (hi, MEAS, "left", 1.9)):
            ax.plot(x, y, "o", ms=8, c=c, mec="white")
            ax.text(
                x + offset,
                y,
                f"{x:.1f}%",
                va="center",
                ha=side,
                weight="bold",
                color=c,
                fontsize=10,
            )
    ax.text(
        0.02,
        0.992,
        "Rejected",
        color=SYN,
        weight="bold",
        transform=ax.transAxes,
        va="top",
    )
    ax.text(
        0.98,
        0.992,
        "Accepted",
        color=MEAS,
        weight="bold",
        transform=ax.transAxes,
        va="top",
        ha="right",
    )
    ax2 = fig.add_axes([0.535, 0.234, 0.386, 0.456])
    axes(ax2, label="Pairwise agreement on all cases (%)", zero=False)
    ax2.set_ylim(-0.52, 3.57)
    ax2.set_xlim(86.7, 89.22)
    ax2.set_xticks([87, 87.5, 88, 88.5, 89])
    fitted = float(ceilings["counts"]["monotone_mc_pct"])
    for y, (label, val) in enumerate(
        (
            (
                "Counts and prior ranks",
                float(ceilings["counts_seats"]["exact_ceiling_pct"]),
            ),
            ("Fitted monotone vote", fitted),
            (
                "Counts and minority size",
                float(ceilings["counts_size"]["exact_ceiling_pct"]),
            ),
            ("Local counts only", float(ceilings["counts"]["exact_ceiling_pct"])),
        )
    ):
        c = MEAS if y == 1 else INK
        row = 3 - y
        ax2.text(
            0.02,
            row + 0.205,
            label,
            color=c,
            va="bottom",
            fontsize=9.7,
            weight="bold" if y == 1 else "normal",
            transform=ax2.get_yaxis_transform(),
        )
        ax2.plot([86.74, val], [row, row], lw=2.3, color=c, alpha=0.5)
        ax2.plot(
            val,
            row,
            marker="D" if y == 1 else "o",
            ms=6.6,
            c=c,
            mec="white" if y == 1 else c,
            mfc=c if y == 1 else "white",
            mew=1.5,
        )
        ax2.text(
            val + 0.072,
            row,
            f"{val:.2f}",
            va="center",
            color=c,
            fontsize=9.8,
            weight="bold",
        )
    export(fig, out, "information")


def cost(root, out):
    rates = {r["policy"]: r for r in read(root / "cost/summary.csv")}
    roster = read(root / "cost/roster.csv")
    fig = page(
        "How many votes does the decision require?",
        "Exact early stopping preserves the fitted verdict. The pilot needs five votes on each of 588 pairs to identify disagreements.",
        "Exploratory. Each new pair costs one unit per judge queried. Right panel uses nested rosters chosen by an earlier ranking.",
        h=5.75,
    )
    heading(fig, 0.036, 0.78, "A    Judges queried on a new pair")
    heading(fig, 0.548, 0.78, "B    Agreement relative to choosing one judge")
    ax = fig.add_axes([0.22, 0.215, 0.271, 0.476])
    axes(ax, label="Mean judgments per pair", zero=False)
    ax.set_xlim(0, 4.18)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_ylim(-0.5, 4.5)
    for j, (k, title, c) in enumerate(
        (
            ("majority", "Majority", MUTED),
            ("monotone", "Monotone", MEAS),
            ("delegate", "Favor one in ties", INK),
            ("cheap", "Cheapest in ties", SYN),
            ("single", "Pick one judge", MUTED),
        )
    ):
        y = 4 - j
        data = rates[k]
        x = float(data["eval_adaptive"])
        ax.barh(y, x, height=0.38, color=c, zorder=2)
        ax.text(x + 0.1, y, f"{x:.2f}", va="center", color=c, weight="bold")
        ax.text(
            (0.036 - 0.22) / 0.271,
            y,
            title,
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=10,
            color=c,
        )
    ax = fig.add_axes([0.61, 0.215, 0.344, 0.476])
    axes(ax, axis="y", label="Percentage points")
    ax.set_ylim(-2.6, 1.44)
    x = np.arange(len(roster))
    ax.set_xlim(-0.22, 3.19)
    ax.set_xticks(
        x,
        [
            f"Top {r['top']}\n{r['teams']} team" + ("s" if int(r["teams"]) != 1 else "")
            for r in roster
        ],
    )
    for k, label, c, symbol in (
        ("majority", "Majority", MUTED, "s"),
        ("monotone", "Monotone", MEAS, "o"),
        ("cheap", "Cheapest", SYN, "D"),
    ):
        diffs = [float(r[k]) - float(r["single"]) for r in roster]
        ax.plot(
            x,
            diffs,
            marker=symbol,
            c=c,
            lw=1.9,
            ms=6.7,
            mec="white",
            mew=0.6,
            label=label,
        )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.555, 0.765),
        fontsize=9,
        ncol=3,
        columnspacing=1.05,
        handlelength=1.35,
        frameon=False,
    )
    export(fig, out, "cost")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    with style():
        forest(args.root, args.out)
        insight(args.root, args.out)
        cost(args.root, args.out)
