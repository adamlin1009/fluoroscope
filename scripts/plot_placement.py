"""Plot the planned contrast with secondary estimates and crossed intervals."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def plot(source, out):
    with source.open() as f:
        data = {(r["regime"], r["majority"], r["metric"]): r for r in csv.DictReader(f)}
    ink, blue, muted, rosette = "#183047", "#006990", "#45637D", "#A6441A"
    fig = Figure(figsize=(10.4, 5.1), facecolor="white")
    fig.text(
        0.035,
        0.916,
        "Do errors depend on where the cue fails?",
        color=ink,
        weight="bold",
        size=16,
    )
    fig.text(
        0.035,
        0.851,
        "The named method wins 75% of the time under both policies. Only the location of misleading names changes.",
        size=10.5,
        color=muted,
    )
    diff = "narrow_minus_wide"
    lines = [
        ("narrow_unreliable", "all", "overall", "On close comparisons"),
        ("wide_unreliable", "all", "overall", "On clear comparisons"),
        (diff, "all", "overall", "Close minus clear"),
        (diff, "all", "false_approval", "False approvals"),
        (diff, "all", "true_rejection", "True rejections"),
        (diff, "yes", "overall", "Majority agrees with mean"),
        (diff, "no", "overall", "Majority disagrees"),
    ]
    y = [7.2, 6.2, 5.2, 3.6, 2.6, 1.6, 0.6]
    ax = fig.add_axes([0.318, 0.205, 0.38, 0.55])
    ax.set_ylim(0, 7.85)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, colors=muted, labelsize=9)
    ax.set_xlabel("Percentage points", color=muted, labelpad=7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e4ebf0", linewidth=0.75)
    ax.axvline(0, color="#6f8293", lw=1.05)
    for x, t in (
        (0.035, "Misleading names"),
        (0.318, "Change in error, 90% vs 50% training"),
        (0.742, "Estimate and 95% interval"),
    ):
        fig.text(x, 0.773, t, size=10, weight="bold", color=ink)

    def location(v):
        return 0.205 + 0.55 * v / 7.85

    fig.text(
        0.035,
        location(4.35),
        "Breakdown of close minus clear",
        color=ink,
        size=9.6,
        weight="bold",
        va="center",
    )
    for i, ((key, g, m, label), v) in enumerate(zip(lines, y, strict=True)):
        r = data[key, g, m]
        center, low, high = (
            float(r[k]) for k in ("change_pp", "crossed_lower_pp", "crossed_upper_pp")
        )
        c = blue if i < 3 else rosette
        style = "bold" if i == 2 else "normal"
        fig.text(
            0.035, location(v), label, color=ink, size=10.4, weight=style, va="center"
        )
        ax.plot([low, high], [v, v], lw=2, color=c, solid_capstyle="round")
        ax.scatter(
            [center],
            [v],
            c=c,
            zorder=3,
            s=50 if i == 2 else 32,
            marker="D" if i == 2 else "o",
        )
        label = f"{center:+.2f}    [{low:+.2f}, {high:+.2f}]".replace("-", "−")
        fig.text(
            0.742, location(v), label, color=c, size=10.1, weight=style, va="center"
        )
    ax.margins(x=0.09)
    fig.text(
        0.035,
        0.05,
        "Qwen3-8B   •   6 training blocks × 144 matched families   •   Paired bootstrap intervals   •   Development data",
        color=muted,
        size=9,
    )
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            out / f"placement.{ext}", dpi=300, metadata={"Creator": "Fluoroscope"}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        plot(args.source, args.out)
