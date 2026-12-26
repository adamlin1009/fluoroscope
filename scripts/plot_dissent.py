"""Costs of permitting multiple dissent exceptions with scarce audit labels."""

import argparse
from pathlib import Path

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
from dissent_allocate import BUDGETS, TASKS

NAMES = ("Summaries", "Harmlessness", "Helpfulness")


def exceptions(root, out):
    rows = {
        r["task"]: r
        for r in read(root / "results/intervals.csv")
        if r["contrast"] == "eight_minus_four"
    }
    bands = {
        r["task"]: r
        for r in read(root / "checks/joint.csv")
        if r["contrast"] == "eight_minus_four"
    }
    paired = {r["task"]: r for r in read(root / "checks/decisions.csv")}
    fig = page(
        "With 25 labels, extra exceptions can cost more than they recover",
        "Each trio uses the same sample to choose one judge or majority voting (four rules), or to learn when each dissenter wins (eight).",
        "Summaries were the planned test. Both Anthropic analyses reuse previously examined data. Gains are percentage points.",
        5.5,
    )
    heading(fig, 0.036, 0.765, "A    Agreement with reference")
    heading(fig, 0.576, 0.765, "B    What changes on the very same draw?")
    fig.text(
        0.036,
        0.71,
        "Eight minus four    /    95% resampling intervals",
        color=MUTED,
        size=9.6,
    )
    fig.text(
        0.576,
        0.71,
        "Additional exceptions, averaged over audits and trios",
        color=MUTED,
        size=9.6,
    )
    left = fig.add_axes([0.211, 0.20, 0.289, 0.46])
    axes(left, label="Change in agreement")
    left.set(xlim=(-0.85, 0.25), ylim=(-0.52, 2.52))
    right = fig.add_axes([0.58, 0.20, 0.36, 0.46])
    axes(right, label="Contribution to the change")
    right.set(xlim=(-1.08, 0.81), ylim=(-0.52, 2.52))
    for j, (task, label) in enumerate(zip(TASKS, NAMES, strict=True)):
        y = 2 - j
        left.text(
            -0.605,
            y,
            label,
            va="center",
            weight="bold" if j == 0 else "normal",
            transform=left.get_yaxis_transform(),
            size=10,
        )
        point(left, y + 0.075, rows[task], MEAS)
        point(
            left,
            y - 0.135,
            bands[task],
            MUTED,
            "s",
            ("observed_pp", "lower", "upper"),
            True,
        )
        row = paired[task]
        for key, c, sign in [("extra_help_pp", MEAS, 1), ("extra_harm_pp", SYN, -1)]:
            val = float(row[key])
            right.barh(y, val, height=0.29, color=c)
            right.text(
                val + sign * 0.037,
                y,
                number(val),
                va="center",
                ha="left" if sign > 0 else "right",
                color=c,
                size=10,
                weight="bold",
            )
    fig.text(0.037, 0.65, "●  Fixed pilot", size=9, color=MEAS)
    fig.text(0.037, 0.606, "□  New pilot too", size=9, color=MUTED)
    fig.text(0.582, 0.637, "Mistakes", color=SYN, size=9.3)
    fig.text(0.934, 0.637, "Recoveries", color=MEAS, size=9.3, ha="right")
    export(fig, out, "exceptions")


def budgets(root, out):
    stats = {
        (r["task"], r["method"], int(r["budget"])): float(r["gain_pp"])
        for r in read(root / "results/estimates.csv")
        if r["allocation"] == "minimax"
    }
    head = {r["task"]: r for r in read(root / "results/summary.csv")}
    fig = page(
        "The budget changes which rule is worth learning",
        "Expected agreement relative to always voting. The dotted ceiling uses evaluation answers to choose among all eight rules.",
        "All 286 trios of 13 judges per task. Each point averages every possible label draw under the fixed allocation.",
        4.95,
    )
    for j, (task, name) in enumerate(zip(TASKS, NAMES, strict=True)):
        x = 0.088 + 0.31 * j
        heading(fig, x, 0.685, name)
        ax = fig.add_axes([x, 0.207, 0.25, 0.452])
        axes(ax, axis="y", label="Gain over majority (points)" if not j else "")
        ax.set(
            xlim=(1, 54),
            xticks=BUDGETS,
            xlabel="Pilot labels",
            ylim=(-2.7, 6.1),
            yticks=[-2, 0, 2, 4, 6],
        )
        if j:
            ax.tick_params(labelleft=False)
        ax.axhline(
            float(head[task]["oracle_eight_pp"]), color=MUTED, lw=1.4, ls=(0, (2, 2))
        )
        for mode, label, col, marker in [
            ("single", "One judge", INK, "^"),
            ("four", "Four rules", MEAS, "o"),
            ("eight", "Eight rules", SYN, "s"),
        ]:
            values = [stats[task, mode, b] for b in BUDGETS]
            ax.plot(
                BUDGETS,
                values,
                c=col,
                marker=marker,
                lw=1.9,
                ms=5.5,
                mec="white",
                mew=0.65,
                label=label,
            )
        if j == 0:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="upper left",
                bbox_to_anchor=(0.068, 0.84),
                frameon=False,
                ncol=3,
                fontsize=9.8,
            )
    export(fig, out, "labels")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with style():
        exceptions(a.root, a.out)
        budgets(a.root, a.out)
