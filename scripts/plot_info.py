"""Draw the Stanford information bound and both studies' paired comparisons."""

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
    range_mark,
    read,
    style,
)


def by(root, path, key):
    return {r[key]: r for r in read(root / path)}


def limit(root, out):
    f = by(root, "results/finite.csv", "features")["counts_size"]
    cf = by(root, "results/comparisons.csv", "comparator")["counts_size"]
    cj = by(root, "sensitivity/joint.csv", "comparator")["counts_size"]
    drops = read(root / "results/sensitivity.csv")
    estimate = float(f["difference_pp"])
    fig = page(
        "Where does the weighted vote beat the local rule?",
        "Stanford preferences  /  89 teams of five  /  25 labels per team  /  The local rule gets to use hindsight.",
        "One shared rule sees the size of the minority, the number of audit examples with these dissenters and their number of wins.",
        h=6.05,
    )
    heading(fig, 0.036, 0.788, "What varies")
    heading(fig, 0.355, 0.788, "Weighted vote minus best local rule")
    heading(fig, 0.778, 0.788, "Range in points")
    ax = fig.add_axes([0.355, 0.201, 0.382, 0.552])
    axes(ax, label="Difference in agreement (percentage points)")
    ax.set_xlim(-0.32, 0.73)
    ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
    ax.set_ylim(-0.61, 4.61)
    ax.axvline(estimate, color=MEAS, ls=(0, (3, 3)), lw=1.05, alpha=0.68)

    def label(y, title, note, lo, hi, col):
        t = ax.get_yaxis_transform()
        ax.text(
            -0.835,
            y + 0.13,
            title,
            transform=t,
            ha="left",
            va="center",
            size=10.2,
            weight="bold",
        )
        ax.text(
            -0.835,
            y - 0.18,
            note,
            transform=t,
            ha="left",
            va="center",
            size=8.9,
            color=MUTED,
        )
        ax.text(
            1.11,
            y,
            f"{number(lo)}   to   {number(hi)}",
            transform=t,
            ha="left",
            va="center",
            size=10.3,
            color=col,
        )

    for y, r, tag, note, lo, hi in [
        (
            4,
            f,
            "Simulation only",
            "99% bound on the fixed archive",
            "lower_mc_only",
            "upper_mc_only",
        ),
        (
            3,
            cf,
            "Evaluation posts",
            "95% range across 4,000 resamples",
            "conditional_low",
            "conditional_high",
        ),
        (
            2,
            cj,
            "Both pilot and evaluation posts",
            "95% range across 500 refits",
            "joint_low",
            "joint_high",
        ),
    ]:
        a, b = float(r[lo]), float(r[hi])
        c = MEAS if y == 4 else INK
        label(y, tag, note, a, b, c)
        range_mark(ax, y, a, b, c, ends=True)
        if y == 4:
            ax.plot(estimate, y, "o", ms=7.5, mec="white", mew=0.8, color=c, zorder=4)
    for y, key, title, note in [
        (1, "omit_community", "Remove one community", "18 estimates, same judge pool"),
        (
            0,
            "omit_namespace",
            "Remove one model namespace",
            "6 estimates, 4 to 20 teams remain",
        ),
    ]:
        values = sorted(float(r["vs_counts_size"]) for r in drops if r["case"] == key)
        label(y, title, note, values[0], values[-1], SYN)
        if y:
            range_mark(ax, y, values[0], values[-1], SYN, ends=True)
            continue
        for v in values:
            ax.plot(
                v,
                y,
                "o",
                ms=6.6,
                color=SYN,
                alpha=0.83,
                mec="white",
                mew=0.5,
            )
    fig.text(
        0.036,
        0.086,
        f"The dashed line marks the estimate on the fixed archive ({number(estimate)} points). Omission ranges show the minimum and maximum.",
        color=MUTED,
        size=9,
    )
    export(fig, out, "limits")


def decisions(root, rb2, out):
    fig = page(
        "How should five judges use 25 labels?",
        "Weighted vote minus each alternative. Positive values favor the weighted vote. The panels share a scale.",
        "Each study uses its own teams, labels and tie rules. Stanford ridge regression was evaluated only with a fixed pilot.",
        h=5.9,
    )
    label = [
        ("majority", "Ordinary majority"),
        ("unrestricted", "Separate exceptions"),
        ("ridge", "Ridge regression"),
        ("single", "Pick one judge"),
    ]
    heading(fig, 0.036, 0.785, "Alternative")
    for j, (task, rows, joint, sub) in enumerate(
        [
            (
                "RewardBench 2",
                by(rb2, "results/intervals.csv", "reference"),
                by(rb2, "sensitivity/joint.csv", "reference"),
                "462 teams   ·   1,142 prompts",
            ),
            (
                "Stanford preferences",
                by(root, "results/comparisons.csv", "comparator"),
                by(root, "sensitivity/joint.csv", "comparator"),
                "89 teams   ·   1,152 posts",
            ),
        ]
    ):
        x = (0.259, 0.633)[j]
        heading(fig, x, 0.785, task)
        fig.text(x, 0.755, sub, color=MUTED, size=8.8)
        ax = fig.add_axes([x, 0.255, 0.271, 0.475])
        axes(ax, label="Percentage points")
        ax.set_xlim(-1.37, 3.5)
        ax.set_xticks([-1, 0, 1, 2, 3])
        ax.set_ylim(-0.45, 3.43)
        for y, (key, title) in enumerate(reversed(label)):
            r = rows[key]
            v = float(r["weighted_minus_other_pp" if j else "estimate_pp"])
            lo, hi = (
                float(r[k])
                for k in (
                    ("conditional_low", "conditional_high")
                    if j
                    else ("lower_pp", "upper_pp")
                )
            )
            range_mark(ax, y + 0.085, lo, hi, MEAS, ends=True, width=1.9)
            ax.plot(
                v, y + 0.085, "o", ms=6.8, color=MEAS, mec="white", mew=0.7, zorder=3
            )
            if not (j and key == "ridge"):
                s = joint[key]
                a, b = (
                    float(s[k])
                    for k in (("joint_low", "joint_high") if j else ("lower", "upper"))
                )
                range_mark(ax, y - 0.10, a, b, SYN, ends=True, width=1.6)
            ax.text(
                1.036,
                y,
                number(v),
                transform=ax.get_yaxis_transform(),
                va="center",
                color=INK,
                size=10,
                weight="bold",
            )
            if not j:
                ax.text(
                    -0.824,
                    y,
                    title,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    size=10.3,
                )
    fig.text(
        0.036,
        0.094,
        "●    Estimate and 95% interval with a fixed pilot",
        color=MEAS,
        weight="bold",
        size=9.4,
    )
    fig.text(
        0.51,
        0.094,
        "—    95% range when both sets of examples vary",
        color=SYN,
        weight="bold",
        size=9.4,
    )
    export(fig, out, "decisions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--rb2-root", type=Path, default=Path("docs/research/monotone"))
    args = cli.parse_args()
    with style():
        limit(args.root, args.out)
        decisions(args.root, args.rb2_root, args.out)
