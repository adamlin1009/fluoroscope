"""Render the exploratory audit-size contrast from the stored paired table."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
INK = "#182e45"
SOURCES = [
    ("rb2", "RewardBench 2", "#006990", "o"),
    ("shp", "Stanford", "#ac4410", "D"),
]


def draw(folder=HERE):
    with (folder / "paired.csv").open() as f:
        table = {(r["source"], r["budget"]): r for r in csv.DictReader(f)}
    with mpl.rc_context(
        {
            "pdf.fonttype": 42,
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    ):
        fig = plt.figure(figsize=(9.2, 4.35), facecolor="white")
        left, right = (
            fig.add_axes([0.085, 0.295, 0.455, 0.45]),
            fig.add_axes([0.642, 0.295, 0.314, 0.45]),
        )
        fig.text(
            0.035,
            0.91,
            "Does a larger audit help the vote more than the single judge?",
            size=15,
            weight="bold",
        )
        fig.text(
            0.035,
            0.845,
            "Difference in reference agreement, in percentage points. Each comparison uses the same team and labels.",
            size=10,
        )
        left.set_title(
            "Ridge vote minus selected judge",
            loc="left",
            size=11,
            weight="bold",
            pad=10,
            color=INK,
        )
        right.set_title(
            "Change from 25 to all labels",
            loc="left",
            size=11,
            weight="bold",
            pad=10,
            color=INK,
        )
        for ax in (left, right):
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, labelsize=9)
        left.set(
            xlim=(-0.12, 3.22),
            ylim=(-0.6, 1.14),
            xticks=range(4),
            xticklabels=["25", "50", "100", "All"],
            yticks=[-0.5, 0, 0.5, 1],
            yticklabels=["−0.5", "0", "+0.5", "+1.0"],
        )
        left.set_xlabel("Pilot disagreements labeled", size=9, labelpad=7)
        left.yaxis.grid(True, color="#dce5ec")
        left.axhline(0, color="#8096a7", lw=1)
        right.set(
            xlim=(-0.06, 1.55),
            ylim=(-0.6, 1.66),
            yticks=[],
            xticks=[0, 0.5, 1, 1.5],
            xticklabels=["0", "+0.5", "+1.0", "+1.5"],
        )
        right.xaxis.grid(True, color="#dce5ec")
        right.axvline(0, color="#8096a7", lw=1)
        for i, (src, title, color, marker) in enumerate(SOURCES):
            points = [
                float(table[src, b]["ridge_minus_single_pp"])
                for b in ("25", "50", "100", "all")
            ]
            left.plot(
                range(4),
                points,
                marker=marker,
                color=color,
                lw=2,
                ms=6,
                markeredgecolor="white",
                markeredgewidth=0.65,
            )
            left.text(
                0.48 if i == 1 else 1.05,
                0.54 if i == 1 else -0.24,
                title,
                color=color,
                weight="bold",
                size=9,
            )
            row = table[src, "all-minus-25"]
            gain, lo, hi = [
                float(row[x]) for x in ("ridge_minus_single_pp", "low_pp", "high_pp")
            ]
            y = 1 - i
            right.plot([lo, hi], [y, y], color=color, lw=1.8, marker="|", ms=8)
            right.plot(gain, y, color=color, marker=marker, ms=7)
            right.text(0.018, y + 0.22, title, color=color, weight="bold", size=9)
            right.text(
                1.54, y + 0.22, f"{gain:+.2f}  [{lo:.2f}, {hi:.2f}]", ha="right", size=9
            )
        fig.text(
            0.035,
            0.104,
            "“All” uses every pilot disagreement, averaging 341 labels on RewardBench 2 and 448 on Stanford.",
            size=9,
        )
        fig.text(
            0.035,
            0.052,
            "Exploratory. Ranges cover the middle 95% of 500 paired refits per archive. No uncertainty estimates at 50 or 100.",
            size=9,
        )
        fig.savefig(folder / "budgets.png", dpi=300)
        fig.savefig(
            folder / "budgets.pdf", metadata={"CreationDate": None, "ModDate": None}
        )
        plt.close(fig)


if __name__ == "__main__":
    draw()
