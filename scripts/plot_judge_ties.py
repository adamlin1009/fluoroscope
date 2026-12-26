"""Generate vector and high-resolution panels from the checked tie comparisons."""

import argparse
from pathlib import Path

import numpy as np
from audit_graphics import (
    GRID,
    INK,
    MEAS,
    MUTED,
    SYN,
    axes,
    export,
    heading,
    page,
    point,
    read,
    style,
)
from check_audit_figures import check

TITLES = {"rb2": "RewardBench 2", "shp": "Stanford preferences"}
LABELS = ("25", "50", "100", "all")
KEYS = ("point", "low", "high")
MOSS = "#33734F"
COLORS = {"weighted": SYN, "delegate": INK, "cheap": MEAS}
NAMES = ("ties", "budgets", "evidence")


def num(v, d=2):
    return f"{float(v):+.{d}f}".replace("-", "−")


def interval(record, d=2):
    v, a, b = [num(record[k], d) for k in KEYS]
    return f"{v}   [{a}, {b}]"


def joint(root, src):
    return {
        (r["budget"], r["metric"]): r
        for r in read(root / f"sensitivity/{src}/joint.csv")
        if r["group"] == "all"
    }


def ties(root, out):
    fig = page(
        "The tie rule changes both agreement and calls",
        "Each team labels 25 disagreements. The three rules tie on the pilot by construction. The baseline selects one judge.",
        "Ranges show the central 95% of 500 paired refits of each archive. Calls count equal-cost judgments on a new pair, after screening.",
        h=6.05,
    )
    for x, title in [
        (0.036, "Choice among ties"),
        (0.275, "Agreement vs one judge"),
        (0.573, "Points and 95% range"),
        (0.82, "Calls per pair"),
    ]:
        heading(fig, x, 0.795, title)
    diff = fig.add_axes([0.275, 0.175, 0.266, 0.59])
    axes(diff, label="Percentage points")
    diff.set_xlim(-1.22, 0.37)
    diff.set_xticks(
        [-1, -0.75, -0.5, -0.25, 0, 0.25],
        labels=["−1", "−0.75", "−0.5", "−0.25", "0", "0.25"],
    )
    calls = fig.add_axes([0.825, 0.175, 0.13, 0.59])
    axes(calls, label="Mean calls", zero=False)
    calls.set_xlim(1, 2.69)
    calls.set_xticks([1, 1.5, 2, 2.5])
    calls.axvline(1, lw=1.5, color=MUTED)
    for ax in [diff, calls]:
        ax.set_ylim(-0.65, 7.78)
    for i, (src, title) in enumerate(TITLES.items()):
        start = 7.25 - i * 4.22
        values = joint(root, src)
        trans = diff.get_yaxis_transform()
        diff.text(
            -0.9, start, title, transform=trans, weight="bold", fontsize=10, va="center"
        )
        for j, (rule, desc, marker) in enumerate(
            [
                ("weighted", "Fewest exceptions", "o"),
                ("delegate", "One judge if tied", "D"),
                ("cheap", "Lowest estimated cost", "s"),
            ]
        ):
            y = start - (j + 1)
            c = COLORS[rule]
            diff.text(-0.9, y, desc, transform=trans, color=c, va="center", fontsize=10)
            record = values["25", rule + "_vs_single"]
            point(diff, y, record, c, marker, keys=KEYS)
            diff.text(
                1.12,
                y,
                interval(record, 3),
                transform=trans,
                color=INK,
                va="center",
                fontsize=9.35,
            )
            v = float(values["25", rule + "_calls"]["point"])
            calls.barh(y, v - 1, height=0.32, left=1, color=c)
            calls.text(v + 0.065, y, f"{v:.2f}", va="center", fontsize=9.5, color=c)
    export(fig, out, "ties")


def budgets(root, out):
    full = {
        (r["source"], r["budget"]): r
        for r in read(root / "results/summary.csv")
        if r["group"] == "all"
    }
    bound = {
        (r["source"], r["budget"], r["bound"]): float(r["point"])
        for r in read(root / "bounds/constraints.csv")
    }
    fig = page(
        "How much can the choice among tied rules change?",
        "Agreement relative to the member selected at the same budget, and calls required to apply a fitted vote exactly.",
        "“All” uses every pilot disagreement. Green marks show the hindsight maximum for agreement and a lower bound on calls.",
        h=6.7,
    )
    for i, (src, title) in enumerate(TITLES.items()):
        x = 0.092 + i * 0.472
        avg = float(full[src, "all"]["labels"])
        heading(fig, x, 0.807, title + f"   /   Full pilot averages {avg:.0f} labels")
        gap = fig.add_axes([x, 0.51, 0.392, 0.26])
        cost = fig.add_axes([x, 0.135, 0.392, 0.246])
        for ax in (gap, cost):
            axes(ax, axis="y", label="", zero=ax is gap)
            ax.set_xlim(-0.1, 3.1)
            ax.set_xticks(range(4), ["25", "50", "100", "All"])
        if i == 0:
            gap.set_ylabel("Agreement gap (pp)")
            cost.set_ylabel("Mean calls per pair")
        cost.set_xlabel("Pilot labels per team", labelpad=5)
        gap.set_ylim(-0.71, 0.71)
        gap.set_yticks([-0.6, -0.3, 0, 0.3, 0.6])
        cost.set_ylim(0.94, 2.28)
        cost.set_yticks([1, 1.3, 1.6, 1.9, 2.2])
        cost.axhline(1, lw=1.05, color=MUTED)
        for ax, suffix, alt in [
            (gap, "_vs_single", "highest_vs_single"),
            (cost, "_calls", "calls_at_least"),
        ]:
            a = np.array([bound[src, k, alt] for k in LABELS])
            b = np.array([float(full[src, k]["cheap" + suffix]) for k in LABELS])
            ax.fill_between(range(4), a, b, color=MOSS, alpha=0.075, linewidth=0)
            ax.plot(
                a,
                "^--",
                color=MOSS,
                lw=1.7,
                ms=5,
                markerfacecolor="white",
                markeredgewidth=1.2,
                zorder=2,
            )
            for rule, mark in [("weighted", "o"), ("cheap", "s")]:
                scores = [float(full[src, k][rule + suffix]) for k in LABELS]
                ax.plot(
                    scores,
                    marker=mark,
                    color=COLORS[rule],
                    lw=1.85,
                    ms=6 if mark == "o" else 4.5,
                    mfc="white" if mark == "o" else MEAS,
                    mew=1.4,
                    zorder=3,
                )
    for x, c, s in [
        (0.092, SYN, "○   Fewest exceptions"),
        (0.351, MEAS, "■   Lowest estimated cost"),
        (0.589, MOSS, "△   Bounds for pilot maximizers"),
    ]:
        fig.text(x, 0.412, s, color=c, fontsize=9.7, weight="bold")
    export(fig, out, "budgets")


def evidence(root, out):
    fig = page(
        "What changes when the local rule sees the dissenters’ ranks?",
        "Selected judge minus the best shared mapping of the listed inputs. The mapping can use evaluation labels to optimize its choices.",
        "25 labels per team. Central 95% of 500 paired refits with each ceiling reoptimized. The ceilings require hindsight.",
        h=5.2,
    )
    heading(fig, 0.036, 0.752, "What the local rule sees")
    heading(fig, 0.35, 0.752, "Selected judge minus hindsight ceiling")
    heading(fig, 0.761, 0.752, "Points and 95% range")
    ax = fig.add_axes([0.35, 0.207, 0.37, 0.515])
    axes(ax, label="Difference in agreement (percentage points)")
    ax.set_ylim(-0.6, 5.86)
    ax.set_xlim(-1.58, 1.64)
    ax.set_xticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    trans = ax.get_yaxis_transform()
    for i, (src, title) in enumerate(TITLES.items()):
        records = joint(root, src)
        start = 5.22 - i * 3.20
        ax.text(-0.85, start, title, va="center", transform=trans, weight="bold")
        for j, (key, label, color, mark) in enumerate(
            [
                ("counts_size", "Local counts and minority size", MEAS, "o"),
                ("counts_ranks", "Local counts and seat ranks", SYN, "s"),
            ]
        ):
            y = start - j - 1
            row = records["25", "single_vs_" + key]
            point(ax, y, row, color, mark, keys=KEYS)
            ax.text(
                -0.85, y, label, va="center", color=color, transform=trans, fontsize=9.9
            )
            ax.text(1.105, y, interval(row), va="center", transform=trans, fontsize=9.8)
    ax.axhline(2.58, lw=0.9, color=GRID, zorder=1)
    export(fig, out, "evidence")


def generate(root, out, ref=None):
    with style():
        for draw in (ties, budgets, evidence):
            draw(root, out)
    for name in NAMES:
        check(out, name, ref)
    print("Verified", len(NAMES), "vector PDF and 300 DPI PNG pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    generate(args.root, args.out, args.compare)
