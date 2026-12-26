"""Figures for the fixed three-member order comparison. All inputs are aggregate."""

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
from check_audit_figures import check

LABELS = {
    "independent": "Independent orders",
    "shared": "Same order",
    "split": "Random 2–1 split",
    "assigned": "Pilot assignment",
    "stable_choice": "Most stable",
    "selected": "25-label choice",
    "selected_twice": "Choice in both orders",
    "selected_centered": "Slot-corrected choice",
    "qwen": "Qwen2.5 1.5B",
    "smol": "SmolLM2 1.7B",
    "olmo": "OLMo 2 1B",
}


def panels(root, out, stage):
    data = {(r["task"], r["comparator"]): r for r in read(root / "comparisons.csv")}
    caption = (
        "Pilot   ·   309 counties in 8 states or equivalents"
        if stage == "pilot"
        else "Assessment   ·   1,024 counties in 43 states"
    )
    meta = (
        "Same counties used to fit and measure the rule."
        if stage == "pilot"
        else "Order assignment fitted on other states."
    )
    fig = page(
        "What does coordinating three judges buy?",
        caption
        + "   /   Two subtraction questions per county, each observed in both answer orders.",
        "Ranges cover the middle 95% of 4,000 paired county resamples with the fitted choices fixed.  "
        + meta,
        h=6.55,
    )
    levels = [
        ("assigned", 10.1),
        ("independent", 9.1),
        ("shared", 8.1),
        ("split", 7.1),
        ("qwen", 5.65),
        ("smol", 4.65),
        ("olmo", 3.65),
        ("stable_choice", 2.25),
        ("selected", 1.25),
        ("selected_centered", 0.25),
        ("selected_twice", -0.75),
    ]
    levels = [(name, y) for name, y in levels if ("net", name) in data]
    for x, txt in [
        (0.035, "Decision rule"),
        (0.255, "Calls"),
        (0.329, "Correct"),
        (0.451, "Assignment advantage"),
        (0.754, "Points and 95% range"),
    ]:
        heading(fig, x, 0.823, txt)
    ax = fig.add_axes([0.449, 0.158, 0.262, 0.638])
    axes(ax)
    low, high = -1.32, 10.72
    ax.set_ylim(low, high)
    ax.set_xticks([])
    bounds = [
        float(data["net", name][key])
        for name, _ in levels
        for key in ("county_low_pp", "county_high_pp")
    ]
    step = next(
        s
        for s in [0.25, 0.5, 1, 2, 3, 5, 10, 20, 25, 50, 100]
        if s * 4 >= max(bounds) - min(bounds)
    )
    left = np.floor(min(bounds) / step) * step
    right = np.ceil(max(bounds) / step) * step
    ax.set_xlim(left - 0.32 * step, right + 0.32 * step)
    ax.set_xticks(np.arange(left, right + step / 2, step))
    for rule, y in levels:
        loc = 0.158 + 0.638 * (y - low) / (high - low)
        rec = data["net", rule]
        c = MEAS if rule == "independent" else SYN if rule == "selected" else INK
        if rule in ("independent", "selected"):
            ax.axhspan(y - 0.48, y + 0.48, color="#eef4f6", zorder=0)
        weight = "bold" if rule in ("assigned", "selected", "independent") else "normal"
        for x, txt in [
            (0.035, LABELS[rule]),
            (0.270, rec["calls"]),
            (0.329, f"{float(rec['accuracy_pct']):.2f}%"),
        ]:
            fig.text(x, loc, txt, fontsize=9.5, va="center", color=c, weight=weight)
        if rule != "assigned":
            v, lo, hi = point(
                ax,
                y,
                rec,
                c=c,
                keys=("assigned_minus_pp", "county_low_pp", "county_high_pp"),
            )
            fig.text(
                0.754,
                loc,
                f"{number(v)}   [{number(lo)}, {number(hi)}]",
                va="center",
                color=c,
                fontsize=9.5,
                weight=weight,
            )
        else:
            fig.text(0.754, loc, "Reference", va="center", color=MUTED, fontsize=9.5)
    export(fig, out, "allocation")


def opportunity(root, out, stage):
    data = {(r["task"], r["comparator"]): r for r in read(root / "comparisons.csv")}
    label = "Pilot" if stage == "pilot" else "Assessment"
    note = "Lines are maximum feasible accuracy differences for these predictions under each label constraint. They are not statistical intervals."
    fig = page(
        "How far could the same decisions move accuracy?",
        label
        + "   /   The correct answer reverses when the requested period changes. This limits the value of switching votes.",
        note,
        h=5.7,
    )
    keys = ["independent", "shared", "split", "qwen", "smol", "olmo"]
    for i, (task, title) in enumerate(
        [("net", "Subtract deaths from births"), ("copy", "Look up births")]
    ):
        x = 0.249 + 0.374 * i
        heading(fig, x, 0.742, title)
        ax = fig.add_axes([x, 0.195, 0.315, 0.51])
        axes(ax, label="Assignment advantage (points)")
        ax.set_ylim(-0.66, 5.66)
        maximum = max(float(data[task, n]["unpaired_cap_pp"]) for n in keys)
        span = max(1, np.ceil(maximum * 1.12))
        ax.set_xlim(-span, span)
        for y, n in enumerate(reversed(keys)):
            r = data[task, n]
            raw = float(r["unpaired_cap_pp"])
            cap = float(r["paired_cap_pp"])
            actual = float(r["assigned_minus_pp"])
            for bound, c, w in [(raw, "#a8bdc7", 6.5), (cap, MEAS, 2.8)]:
                ax.plot(
                    [-bound, bound], [y, y], c=c, lw=w, solid_capstyle="round", zorder=2
                )
                if not bound:
                    ax.plot(0, y, "|", color=c, ms=7, zorder=3)
            ax.scatter(
                [actual],
                [y],
                s=55,
                marker="D",
                zorder=4,
                facecolor=SYN,
                edgecolor="white",
                linewidth=1.1,
            )
            if i == 0:
                fig.text(
                    0.036,
                    0.195 + 0.51 * (y + 0.66) / 6.32,
                    LABELS[n],
                    va="center",
                    fontsize=10,
                )
    for x, c, lab in [
        (0.036, "#758f9d", "Any binary labels"),
        (0.262, MEAS, "Opposite answers required"),
        (0.553, SYN, "Observed difference"),
    ]:
        fig.text(x, 0.819, "◆ " if c == SYN else "━ ", fontsize=11, color=c)
        fig.text(x + 0.023, 0.819, lab, fontsize=10, color=INK)
    export(fig, out, "opportunity")


def draw(folder, out, stage, compare=None):
    with style():
        panels(folder, out, stage)
        opportunity(folder, out, stage)
    for name in ("allocation", "opportunity"):
        check(out, name, compare)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=["pilot", "assessment"])
    p.add_argument("--compare", type=Path)
    a = p.parse_args()
    draw(a.tables, a.out, a.split, a.compare)


if __name__ == "__main__":
    main()
