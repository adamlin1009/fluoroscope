"""HELM identification and calibration checks."""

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
    limits,
    page,
    point,
    range_mark,
    read,
    style,
)


def render(results, audit, out):
    changes = {
        (r["task"], r["metric"]): r
        for r in read(results / "intervals.csv")
        if r["condition"] == "observed_minus_reassigned"
    }
    info = {
        (r["task"], r["information"], r["tolerance_pp"]): r
        for r in read(audit / "identification.csv")
    }
    observed = {
        r["task"]: float(r["gain_pp"]) for r in read(audit / "audit_checks.csv")
    }
    fig = page(
        "Shared errors leave less room for a second opinion",
        "Reassigning the adviser’s answers within each class preserves accuracy. The two peers keep their original votes.",
        "HELM Classic   /   Top intervals resample source groups. Bottom ranges vary unknown labels, keeping the votes fixed.",
        6.45,
    )
    ax = fig.add_axes([0.308, 0.566, 0.392, 0.218])
    axes(ax, label="Observed minus reassigned gain (points)")
    ax.set(xlim=(-4, 25), ylim=(-0.45, 4.05))
    heading(fig, 0.036, 0.804, "A    Change in majority gain")
    heading(fig, 0.731, 0.804, "Difference and 95% interval")
    for y, task, metric in [
        (3.5, "boolq", "gain_pp"),
        (2.55, "boolq", "estimate_pp"),
        (1.05, "imdb", "gain_pp"),
        (0.1, "imdb", "estimate_pp"),
    ]:
        actual = metric == "gain_pp"
        col = MEAS if actual else SYN
        v = point(
            ax,
            y,
            changes[task, metric],
            col,
            "o" if actual else "s",
            ("mean_pp", "lower", "upper"),
            not actual,
        )
        label = "Observed gain" if actual else "Invalid estimate"
        if actual:
            ax.text(
                -0.69,
                y,
                {"boolq": "BoolQ", "imdb": "IMDb"}[task],
                va="center",
                transform=ax.get_yaxis_transform(),
                weight="bold",
            )
        ax.text(
            -0.48, y, label, transform=ax.get_yaxis_transform(), color=col, va="center"
        )
        ax.text(
            1.08,
            y,
            limits(*v),
            transform=ax.get_yaxis_transform(),
            color=col,
            va="center",
        )
    heading(fig, 0.036, 0.402, "B    Possible gains given the information available")
    for j, (task, x, span) in enumerate([("boolq", 0.31, 15), ("imdb", 0.665, 5.5)]):
        ax = fig.add_axes([x, 0.177, 0.285, 0.16])
        axes(ax, label="Majority gain (points)")
        ax.set(xlim=(-span, span), ylim=(-0.5, 3.5))
        heading(fig, x, 0.348, "BoolQ" if j == 0 else "IMDb")
        ax.axvline(observed[task], ls=(0, (3, 3)), c=SYN, lw=1.2)
        for k, (lab, scheme, tol) in enumerate(
            [
                ("Disagreement rate", "overrides_only", ""),
                ("All votes", "full_votes", ""),
                ("Votes + mean accuracy", "mean_accuracy", "0"),
                ("Votes + each accuracy", "model_accuracies", "0"),
            ]
        ):
            r = info[task, scheme, tol]
            a, b = float(r["lower_pp"]), float(r["upper_pp"])
            range_mark(ax, 3 - k, a, b, MEAS if a > 0 else MUTED, ends=True, width=2.4)
            if not j:
                ax.text(
                    -0.96,
                    3 - k,
                    lab,
                    transform=ax.get_yaxis_transform(),
                    color=INK,
                    va="center",
                )
    fig.text(
        0.95,
        0.402,
        "Dashed lines show the actual gains",
        ha="right",
        va="bottom",
        fontsize=9.6,
        color=SYN,
    )
    export(fig, out, "committee")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for fld in ("results", "audit", "out"):
        p.add_argument(fld, type=Path)
    a = p.parse_args()
    with style():
        render(a.results, a.audit, a.out)
