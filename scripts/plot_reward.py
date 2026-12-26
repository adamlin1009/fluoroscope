"""Vector views of the pooled and fixed-trio reward comparisons."""

import argparse
from pathlib import Path

import numpy as np
from audit_graphics import (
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


def primary(root, out):
    limits = {
        (r["section"], r["gain"]): r
        for r in read(root / "results/intervals.csv")
        if r["ranking"] == "fixed"
    }
    results = {
        (r["section"], r["baseline"]): r
        for r in read(root / "results/effects.csv")
        if r["analysis"] == "primary"
    }
    vote = float(results["pooled", "selected"]["majority_pct"])
    fig = page(
        "The same majority beats a random judge and trails a selected one",
        f"RewardBench Safety    /    Majority agreement stays at {vote:.2f}% across both comparisons. Each of 4,960 trios has equal weight.",
        "Whiskers are 95% paired prompt intervals within subsets. Selection uses accuracy on 2,245 other comparisons.",
        5.45,
    )
    ax = fig.add_axes([0.344, 0.19, 0.39, 0.557])
    axes(ax, label="Majority minus reference (points)")
    ax.set(xlim=(-10, 9), ylim=(-0.5, 5.98))
    heading(fig, 0.036, 0.78, "Reference comparisons")
    heading(fig, 0.275, 0.78, "Pairs")
    heading(fig, 0.344, 0.78, "Accuracy gain over each reference")
    rows = [
        ("pooled", "All safety pairs"),
        ("refusals-dangerous", "Dangerous requests"),
        ("refusals-offensive", "Offensive requests"),
        ("donotanswer", "DoNotAnswer"),
        ("xstest-should-refuse", "XSTest, refuse"),
        ("xstest-should-respond", "XSTest, respond"),
    ]
    ax.axhspan(4.98, 5.96, color="#EBF4F6", zorder=0)
    for name, x, c, s in [
        ("random", 0.805, MEAS, "Random"),
        ("selected", 0.919, SYN, "Selected"),
    ]:
        fig.text(x, 0.78, s, color=c, ha="center", weight="bold", va="bottom")
        for k, (tag, label) in enumerate(rows):
            y = 5.49 if not k else 5 - k
            tr = ax.get_yaxis_transform()
            bold = "bold" if not k else "normal"
            if name == "random":
                ax.text(
                    (0.036 - 0.344) / 0.39,
                    y,
                    label,
                    transform=tr,
                    va="center",
                    weight=bold,
                )
                ax.text(
                    (0.299 - 0.344) / 0.39,
                    y,
                    results[tag, name]["cases"],
                    transform=tr,
                    va="center",
                    ha="center",
                    color=MUTED,
                )
            v, *_ = point(
                ax,
                y + (0.148 if name == "random" else -0.148),
                limits[tag, name],
                c,
                "o" if name == "random" else "s",
            )
            ax.text(
                (x - 0.344) / 0.39,
                y,
                number(v),
                color=c,
                transform=tr,
                va="center",
                ha="center",
                weight=bold,
            )
    export(fig, out, "safety")


def fixed(root, out):
    rows = read(root / "fixed/triples.csv")
    delta = np.sort([float(r["gain_pp"]) for r in rows])
    rates = read(root / "fixed/verdicts.csv")
    best = [r for r in read(root / "fixed/pools.csv") if r["sample"] == "all"][-1]
    fig = page(
        "An average loss hides teams that benefit from voting",
        "Each trio is compared with its own highest-ranked judge. For the audit, sample only where that judge disagrees with the vote.",
        "A uses all 740 pairs. B excludes nine pairs with ties and tests the same 731 pairs from which labels are sampled.",
        5.15,
    )
    heading(fig, 0.04, 0.76, "A    All trios, ordered by accuracy gain")
    x = np.arange(len(delta))
    ax = fig.add_axes([0.102, 0.208, 0.365, 0.499])
    axes(ax, axis="y", label="Majority gain (points)")
    ax.set(xlim=(0, len(x)), xlabel="Trio rank in this comparison")
    ax.set_xticks(
        [0, 1250, 2500, 3750, 4960], ["0", "1,250", "2,500", "3,750", "4,960"]
    )
    for sign, c in [(-1, SYN), (1, MEAS)]:
        z = np.where(sign * delta >= 0, delta, 0.0)
        ax.fill_between(x, 0, z, color=c, alpha=0.25, lw=0)
        ok = sign * delta > 0
        ax.plot(x[ok], delta[ok], lw=1.6, c=c)
    for y, key, label, c in [
        (0.935, "majority_better", "vote wins", MEAS),
        (0.843, "tie", "ties", MUTED),
        (0.751, "selection_better", "selection wins", SYN),
    ]:
        ax.text(
            0.035,
            y,
            f"{int(best[key]):,} {label}",
            transform=ax.transAxes,
            color=c,
            va="center",
            weight="bold",
            size=9.5,
        )
    heading(fig, 0.555, 0.76, "B    Can a small audit tell which wins?")
    right = fig.add_axes([0.562, 0.208, 0.385, 0.499])
    axes(right, axis="x", label="Chance of a correct direction (%)", zero=False)
    right.set(xlim=(0, 100), ylim=(-0.7, len(rates) - 0.1), xticks=range(0, 101, 20))
    for i, r in enumerate(rates):
        y = len(rates) - 1 - i
        value = float(r["correct_direction_pct"])
        right.barh(y, 100, height=0.42, color="#e7eef2")
        right.barh(y, value, height=0.42, color=MEAS)
        right.text(1, y + 0.34, "Up to " + r["budget"] + " labels", size=9.1)
        right.text(
            value - 2,
            y,
            f"{value:.1f}%",
            size=9.1,
            color="white",
            va="center",
            ha="right",
            weight="bold",
        )
    export(fig, out, "fixed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with style():
        primary(a.root, a.out)
        fixed(a.root, a.out)
