"""Compare six-order score averaging with both one-order baselines on all tables."""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

TRUTHS = {"NO": "False claims\napproved", "YES": "True claims\nrejected"}
REFS = {"original": "Original order", "random": "Random order"}
BLOCKS = (*map(str, range(6)), "mean")
INK, GRAY, BLUE, ORANGE = "#162C40", "#536C7C", "#00679A", "#BB4C08"


def read_effects(path: Path):
    """Check signs, block pairing and interval bounds against the full-panel export."""
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["subset"] != "full" or row["group"] != "all":
                continue
            key = row["truth"], row["metric"], row["block"]
            if key in rows or int(row["cases"]) != 100:
                raise ValueError(f"Duplicate or incomplete estimate {key}")
            rows[key] = row
    metrics = (*REFS, "averaged", *(f"averaged_minus_{k}" for k in REFS))
    if rows.keys() != set(product(TRUTHS, metrics, BLOCKS)):
        raise ValueError("Missing full-panel rates or paired changes")
    data = {}
    for truth, ref in product(TRUTHS, REFS):
        key = "averaged_minus_" + ref
        mean = rows[truth, key, "mean"]
        points = np.array([float(rows[truth, key, b]["effect_pp"]) for b in BLOCKS])
        expected = np.array(
            [
                float(rows[truth, "averaged", b]["effect_pp"])
                - float(rows[truth, ref, b]["effect_pp"])
                for b in BLOCKS
            ]
        )
        bounds = np.array(
            [
                [float(mean[f"{source}_{side}_pp"]) for side in ("lower", "upper")]
                for source in ("block", "table")
            ]
        )
        half = 2.570581835636314 * points[:-1].std(ddof=1) / np.sqrt(6)
        if (
            not np.isfinite(points).all()
            or not np.isfinite(bounds).all()
            or (bounds[:, 0] > bounds[:, 1]).any()
            or not np.allclose(points, expected, rtol=0, atol=1e-9)
            or not np.isclose(points[-1], points[:-1].mean(), rtol=0, atol=1e-9)
            or not np.allclose(
                bounds[0], points[-1] + np.array([-half, half]), rtol=0, atol=1e-9
            )
        ):
            raise ValueError(f"Invalid paired estimates or intervals for {truth}/{ref}")
        data[truth, ref] = points, bounds
    return data


def _number(x):
    return f"{x:+.2f}".replace("-", "−") if abs(x) >= 0.005 else "0.00"


def _row(fig, ax, y, ref, data):
    points, (block, table) = data
    center = 0.275 + 0.13 * y
    fig.text(0.181, center, REFS[ref], va="center")
    fig.text(0.687, center, _number(points[-1]), weight="bold", ha="right", va="center")
    # Keep dots in matched block order even when all estimates coincide.
    ax.plot(points[:-1], y + np.linspace(0.34, -0.065, 6), "o", ms=3.6, color="#90A8B6")
    for bounds, offset, color, x in (
        (block, -0.2, BLUE, 0.769),
        (table, -0.35, ORANGE, 0.909),
    ):
        ax.plot(bounds, [y + offset] * 2, "|-", color=color, lw=1.85, ms=6, mew=1.25)
        text = f"[{_number(bounds[0])}, {_number(bounds[1])}]"
        fig.text(x, center, text, ha="center", va="center", size=9)
    ax.plot(points[-1], y - 0.2, "D", ms=6, color=INK, mec="white", mew=0.75)


def plot(effects: Path, out: Path) -> None:
    data = read_effects(effects)
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(
            {
                "text.color": INK,
                "xtick.color": GRAY,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )
        fig = Figure(figsize=(11.6, 5.7), facecolor="white")
        fig.text(
            0.03,
            0.915,
            "Does averaging scores over all six run orders reduce errors?",
            weight="bold",
            size=16,
        )
        fig.text(
            0.03,
            0.848,
            "Qwen3-8B   ·   24 adapters   ·   100 false claims and 100 true claims   ·   Negative values mean fewer errors after averaging.",
        )
        for x, label, align, color in [
            (0.03, "Error", "left", INK),
            (0.181, "Baseline", "left", INK),
            (0.458, "Change in percentage points", "center", INK),
            (0.687, "Mean", "right", INK),
            (0.769, "95% block interval", "center", BLUE),
            (0.909, "95% table interval", "center", ORANGE),
        ]:
            fig.text(x, 0.757, label, ha=align, size=9.3, weight="bold", color=color)
        ax = fig.add_axes([0.322, 0.21, 0.272, 0.52])
        ax.set_ylim(-0.5, 3.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D9E3E9", lw=0.6)
        ax.axvline(0, color=GRAY, ls=(0, (4, 3)), lw=1)
        ax.margins(x=0.085)
        for y in (0.21, 0.47, 0.73):
            fig.add_artist(Line2D([0.03, 0.97], [y, y], lw=0.8, color="#C6D5DC"))
        for truth, center in zip(TRUTHS, (2.5, 0.5), strict=True):
            fig.text(
                0.03, 0.275 + 0.13 * center, TRUTHS[truth], weight="bold", va="center"
            )
            for ref, offset in zip(REFS, (0.5, -0.5), strict=True):
                _row(fig, ax, center + offset, ref, data[truth, ref])
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    ms=4,
                    ls="",
                    color="#90A8B6",
                    label="Blocks 0–5, top to bottom",
                ),
                Line2D([], [], marker="D", ms=5, ls="", color=INK, label="Mean"),
                Line2D(
                    [], [], color=BLUE, lw=2, label="Paired t interval across blocks"
                ),
                Line2D([], [], color=ORANGE, lw=2, label="Paired table bootstrap"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.081),
            ncols=4,
            frameon=False,
            fontsize=9.5,
            columnspacing=1.5,
            handletextpad=0.6,
        )
        fig.text(
            0.03,
            0.038,
            "We average six log margins per prompt. Random order uses the expected error of one uniform draw. Intervals vary blocks or tables separately.",
            size=9.5,
            color=GRAY,
        )
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "averaging.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "averaging.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("effects", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    plot(args.effects, args.out)
