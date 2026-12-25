"""Plot paired rankings, cross-family rankings and transferred decision accuracy."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure


def plot(source, out):
    with source.open() as f:
        rows = {(r["target"], r["metric"], r["arm"]): r for r in csv.DictReader(f)}
    ink, blue, muted, orange = "#183047", "#006990", "#45637D", "#A6441A"
    fig = Figure(figsize=(10.4, 4.95), facecolor="white")
    fig.text(
        0.034,
        0.91,
        "Does naming a method help the reviewer?",
        size=16,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.034,
        0.846,
        "Positive values favor showing the name to the model. Each point compares the same fits on the same cases.",
        size=10,
        color=muted,
    )
    measures = (
        ("rank_named_minus_neutral_pp", "Ranking within pairs"),
        ("across_named_minus_neutral_pp", "Ranking across cases"),
        # External error minus adjusted named error equals named accuracy minus external accuracy.
        ("external_minus_adjusted_pp", "Decision accuracy"),
    )
    for col, (panel, label) in enumerate(
        (
            ("placement", "Synthetic comparisons"),
            ("measurements", "Published measurements"),
        )
    ):
        x = 0.265 + col * 0.377
        ax = fig.add_axes([x, 0.285, 0.327, 0.407])
        ax.set_title(label, size=11, weight="bold", color=ink, pad=12)
        ax.set_xlim(-7, 7)
        ax.set_ylim(-0.5, 2.5)
        ax.set_yticks([])
        ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", length=0, labelsize=9, colors=muted)
        ax.grid(axis="x", color="#e4ebf0", linewidth=0.7)
        ax.axvline(0, color="#75899a", linewidth=1)
        for j, (stat, text) in enumerate(measures):
            if col == 0:
                ax.text(
                    -0.71,
                    2 - j,
                    text,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    size=10.7,
                    color=ink,
                    weight="bold" if j == 2 else "normal",
                )
            for i, (arm, color, marker) in enumerate(
                (("50%", blue, "o"), ("90%", orange, "s"))
            ):
                r = rows[panel, stat, arm]
                avg, lo, hi = (float(r[k]) for k in ("mean", "lower", "upper"))
                if not -7 < lo <= avg <= hi < 7:
                    raise ValueError("Confidence interval outside figure limits")
                ax.errorbar(
                    avg,
                    2 - j + 0.13 - 0.26 * i,
                    xerr=[[avg - lo], [hi - avg]],
                    fmt=marker,
                    ms=5.7,
                    lw=1.6,
                    capsize=3,
                    color=color,
                    label=f"{arm} training" if j == 0 else None,
                )
        if col == 0:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="lower left",
                bbox_to_anchor=(0.022, 0.155),
                frameon=False,
                fontsize=9,
                labelcolor=ink,
            )
    fig.text(
        0.615, 0.175, "Change in percentage points", ha="center", size=10, color=muted
    )
    fig.text(
        0.034,
        0.092,
        "Decision rules learn on the other panel. Both use a 75% reliable cue. Only one shows the name to the model.",
        size=9.5,
        color=ink,
    )
    fig.text(
        0.034,
        0.043,
        "Exploratory   •   Qwen3-8B   •   95% bootstrap intervals resampling training blocks and cases, refitting decision rules",
        size=9,
        color=muted,
    )
    out.mkdir(exist_ok=True, parents=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            out / f"decisions.{ext}", dpi=300, metadata={"Creator": "Fluoroscope"}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        plot(args.source, args.out)
