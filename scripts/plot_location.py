"""Post hoc decision-rule sensitivity of the false-approval interaction."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

MIDPOINTS = {"observed": "Observed", "shared": "Matched"}
RATES = {f"rate_{r}": f"{r}%" for r in range(5, 31, 5)}
INK, GRAY, DOT, BLUE = "#162C40", "#536C7C", "#95ADB9", "#00679A"


def read_effects(source: Path):
    """Require each specified policy once and verify its paired t interval."""
    data = {}
    with source.open(newline="") as f:
        for row in csv.DictReader(f):
            rule = row["rule"]
            if (
                row["contrast"] != "interaction"
                or row["units"] != "pp"
                or rule == "shared_half"
            ):
                continue
            if rule in data or int(row["tables"]) != 100:
                raise ValueError(f"Duplicate rule or unexpected table count for {rule}")
            points = np.array([float(row[f"block{i}"]) for i in range(6)])
            summary = np.array([float(row[k]) for k in ("mean", "lower", "upper")])
            half = 2.570581835636314 * points.std(ddof=1) / np.sqrt(6)
            if not np.isfinite(points).all() or not np.allclose(
                summary, points.mean() + np.array([0, -half, half]), rtol=0, atol=1e-9
            ):
                raise ValueError(f"Invalid summary for {rule}")
            data[rule] = points, summary
    if data.keys() != MIDPOINTS.keys() | RATES.keys():
        raise ValueError("Expected observed and matched results plus six rates")
    return data


def _panel(ax, data, labels, title):
    ax.set_title(title, loc="left", fontsize=11.5, weight="bold", pad=12)
    ax.grid(axis="y", color="#DEE7EC", lw=0.7)
    ax.axhline(0, ls=(0, (4, 3)), lw=1.1, color=GRAY)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_xticks(range(len(labels)), labels=list(labels.values()))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    for x, key in enumerate(labels):
        points, (mean, lo, hi) = data[key]
        # Match the horizontal order of the six blocks at every cutoff.
        ax.plot(
            x + np.array([-0.30, -0.21, -0.12, 0.12, 0.21, 0.30]),
            points,
            "o",
            c=DOT,
            ms=4,
            mew=0,
        )
        ax.plot([x, x], [lo, hi], "_-", lw=2, ms=8, mew=1.6, c=BLUE)
        ax.plot(x, mean, "D", c=INK, ms=7, mec="white", mew=0.7)
        signed = f"{mean:+.2f}".replace("-", "−") if abs(mean) >= 0.005 else "0.00"
        ax.text(
            x,
            -0.185,
            signed,
            ha="center",
            weight="bold",
            transform=ax.get_xaxis_transform(),
        )


def plot(source: Path, out: Path) -> None:
    data = read_effects(source)
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(
            {
                "text.color": INK,
                "axes.labelcolor": INK,
                "xtick.color": INK,
                "ytick.color": GRAY,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )
        fig = Figure(figsize=(11.3, 6.5), facecolor="white")
        fig.text(
            0.038,
            0.925,
            "False-approval interaction under alternative decision rules",
            size=16,
            weight="bold",
        )
        fig.text(
            0.038,
            0.865,
            "Post hoc sensitivity analysis   ·   Qwen3-8B   ·   100 false claims   ·   24 adapters in six matched training blocks",
        )
        fig.subplots_adjust(left=0.105, right=0.97, bottom=0.325, top=0.748, wspace=0.1)
        left, right = fig.subplots(1, 2, sharey=True, width_ratios=[1, 3])
        _panel(left, data, MIDPOINTS, "A   Score midpoints")
        _panel(right, data, RATES, "B   Common false-approval rate")
        left.set_ylabel("Interaction (percentage points)", labelpad=9)
        left.margins(y=0.08)
        left.text(
            -0.07, -0.185, "Mean", ha="right", weight="bold", transform=left.transAxes
        )
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    ls="",
                    ms=4,
                    color=DOT,
                    label="Blocks 0–5, left to right",
                ),
                Line2D([], [], marker="D", ls="", ms=5, color=INK, label="Mean"),
                Line2D(
                    [], [], color=BLUE, lw=2, label="95% t interval across six blocks"
                ),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.151),
            ncols=3,
            frameon=False,
            fontsize=9.5,
            columnspacing=1.8,
            handletextpad=0.6,
        )
        for y, text in (
            (
                0.114,
                "A   Matching gives wish and mention training the same score midpoint while preserving each higher-minus-lower gap.",
            ),
            (
                0.078,
                "B   Each adapter and frame uses a separate cutoff on 400 scores. Tied scores receive fractional votes to reach each target rate.",
            ),
            (
                0.04,
                "Intervals describe variation across training blocks. They exclude uncertainty from estimating the cutoffs on these tables.",
            ),
        ):
            fig.text(0.038, y, text, size=9.2, color=GRAY)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "location.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "location.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    plot(args.source, args.out)
