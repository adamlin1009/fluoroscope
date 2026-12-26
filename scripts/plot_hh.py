"""Conditional uncertainty versus changing the pilot and evaluation pools."""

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


def render(root, out):
    rows = {(r["task"], r["contrast"]): r for r in read(root / "results/intervals.csv")}
    bands = {
        (r["task"], r["contrast"]): r for r in read(root / "diagnostics/joint.csv")
    }
    split = {
        r["task"]: r
        for r in read(root / "quality/decomposition.csv")
        if r["matched_spend"] == "0"
    }
    fig = page(
        "Local labels change both which teams switch and how often",
        "A team starts with its highest-ranked judge. Up to 25 disagreements inform a switch to the majority.",
        "Anthropic comparisons   /   286 trios. The guarded harmlessness comparison was primary. The decomposition is exploratory.",
        5.85,
    )
    heading(fig, 0.036, 0.781, "A    Local pilot minus RewardBench audit")
    ax = fig.add_axes([0.243, 0.197, 0.323, 0.532])
    axes(ax, label="Difference in agreement (points)")
    ax.set(ylim=(-0.7, 4.9), xlim=(-0.58, 1.68))
    heading(fig, 0.627, 0.781, "B    Guarded rule only")
    right = fig.add_axes([0.631, 0.197, 0.315, 0.532])
    axes(right, label="Contribution to difference (points)")
    right.set(xlim=(-0.95, 0.95), ylim=(-0.7, 4.9))
    for j, (task, name) in enumerate(
        [("anthropic_harmless", "Harmlessness"), ("anthropic_helpful", "Helpfulness")]
    ):
        y = 4.38 - 2.96 * j
        ax.text(
            -0.64,
            y,
            name,
            va="center",
            weight="bold",
            transform=ax.get_yaxis_transform(),
        )
        for k, (key, label) in enumerate(
            [
                ("local_minus_source", "Guarded"),
                ("empirical_local_minus_source", "Empirical"),
            ]
        ):
            yc = y - 0.60 - k
            ax.text(-0.64, yc, label, va="center", transform=ax.get_yaxis_transform())
            point(ax, yc + 0.13, rows[task, key], MEAS)
            point(
                ax,
                yc - 0.13,
                bands[task, key],
                MUTED,
                "s",
                ("observed_pp", "lower", "upper"),
                True,
            )
        row = split[task]
        for k, (key, label, c) in enumerate(
            [
                ("quality_pp", "Which teams", MEAS),
                ("volume_pp", "How often", SYN),
                ("total_pp", "Total", INK),
            ]
        ):
            b = y - 0.21 - 0.72 * k
            v = float(row[key])
            right.barh(b, v, height=0.27, color=c)
            right.text(
                0.04 if v < 0 else -0.04,
                b,
                label,
                ha="left" if v < 0 else "right",
                va="center",
                size=9.4,
            )
            right.text(
                v + (0.04 if v > 0 else -0.04),
                b,
                number(v),
                ha="left" if v > 0 else "right",
                va="center",
                color=c,
                weight="bold",
                size=9.4,
            )
    fig.text(
        0.036, 0.731, "●  Fixed pilot     □  All pools varied", color=MUTED, size=9
    )
    export(fig, out, "transfer")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with style():
        render(a.root, a.out)
