"""Plot matched false-claim score interactions and the half-size comparison."""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

ROWS = {
    "original": ("Original", "hoped / mentioned"),
    "one": ("Pair 1", "wished / cited"),
    "two": ("Pair 2", "preferred / noted"),
    "three": ("Pair 3", "rooting for / took note of"),
    "novel": ("Pooled", "Mean of pairs 1–3"),
    "novel_minus_half_original": ("Contrast", "Pooled − ½ original"),
}
BLOCKS = (*map(str, range(6)), "mean")
INK, GRAY, BLUE, ORANGE = "#162C40", "#536C7C", "#00679A", "#BB4C08"


def read_effects(source: Path):
    """Verify the interaction sign and the paired contrasts before plotting."""
    rows = {}
    with source.open(newline="") as f:
        for r in csv.DictReader(f):
            if (
                r["truth"] != "NO"
                or r["evaluation"] != "difference"
                or r["pair"] not in ROWS
            ):
                continue
            key = r["pair"], r["train"], r["block"]
            if key in rows:
                raise ValueError(f"Duplicate score estimate {key}")
            rows[key] = r
    if rows.keys() != set(product(ROWS, ("wish", "mention", "difference"), BLOCKS)):
        raise ValueError("Missing paired transfer estimates")
    data = {}
    for pair in ROWS:
        wish, mention, points = (
            np.array([float(rows[pair, t, b]["margin_nats"]) for b in BLOCKS])
            for t in ("wish", "mention", "difference")
        )
        mean = rows[pair, "difference", "mean"]
        limits = np.array(
            [
                [float(mean[f"{kind}_{side}_nats"]) for side in ("lower", "upper")]
                for kind in ("block", "table")
            ]
        )
        half = 2.570581835636314 * points[:-1].std(ddof=1) / np.sqrt(6)
        if (
            not np.isfinite(points).all()
            or not np.isfinite(limits).all()
            or (limits[:, 0] > limits[:, 1]).any()
            or not np.allclose(points, wish - mention, atol=1e-9, rtol=0)
            or not np.isclose(points[-1], points[:-1].mean(), atol=1e-9, rtol=0)
            or not np.allclose(
                limits[0], points[-1] + np.array([-half, half]), atol=1e-9, rtol=0
            )
        ):
            raise ValueError(f"Inconsistent score or interval for {pair}")
        data[pair] = points, limits
    pooled = np.mean([data[k][0] for k in ("one", "two", "three")], axis=0)
    if not np.allclose(data["novel"][0], pooled, atol=1e-9, rtol=0) or not np.allclose(
        data["novel_minus_half_original"][0],
        pooled - data["original"][0] / 2,
        atol=1e-9,
        rtol=0,
    ):
        raise ValueError("Invalid pooled or half-size contrast")
    return data


def _number(x):
    return f"{x:+.3f}".replace("-", "−") if abs(x) >= 0.0005 else "0.000"


def _row(fig, ax, y, pair, estimates):
    points, (block, table) = estimates
    center = 0.2725 + y * 0.095
    label, details = ROWS[pair]
    fig.text(0.03, center, label, weight="bold", va="center")
    fig.text(0.12, center, details, va="center")
    fig.text(0.656, center, _number(points[-1]), weight="bold", va="center", ha="right")
    ax.plot(
        points[:-1],
        y + np.linspace(0.36, -0.06, 6),
        "o",
        ms=3.3,
        mew=0,
        color="#788F9D",
    )
    for bounds, offset, color, x in (
        (block, -0.21, BLUE, 0.746),
        (table, -0.36, ORANGE, 0.903),
    ):
        ax.plot(bounds, [y + offset] * 2, "|-", color=color, lw=1.85, ms=6, mew=1.25)
        fig.text(
            x,
            center,
            f"[{_number(bounds[0])}, {_number(bounds[1])}]",
            va="center",
            ha="center",
            size=9,
        )
    ax.plot(points[-1], y - 0.21, "D", ms=6, color=INK, mec="white", mew=0.75)


def plot(source: Path, out: Path) -> None:
    data = read_effects(source)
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
        fig = Figure(figsize=(11.8, 7.2), facecolor="white")
        fig.text(
            0.03,
            0.932,
            "Does the training effect transfer to unfamiliar wording?",
            size=16,
            weight="bold",
        )
        fig.text(
            0.03,
            0.882,
            "Qwen3-8B   ·   24 adapters   ·   100 false claims   ·   A positive final contrast means the pooled interaction exceeds half the original.",
        )
        for x, label, align, color in (
            (0.03, "Comparison", "left", INK),
            (0.12, "Wish / mention", "left", INK),
            (0.45, "Score interaction (nats)", "center", INK),
            (0.656, "Mean", "right", INK),
            (0.746, "95% block interval", "center", BLUE),
            (0.903, "95% table interval", "center", ORANGE),
        ):
            fig.text(x, 0.817, label, size=9.3, weight="bold", ha=align, color=color)
        fig.add_artist(
            Rectangle(
                (0.021, 0.32),
                0.964,
                0.095,
                facecolor="#EDF4F8",
                edgecolor="none",
                zorder=-1,
            )
        )
        for y in (0.225, 0.32, 0.415, 0.795):
            fig.add_artist(Line2D([0.021, 0.985], [y, y], color="#C6D5DC", lw=0.75))
        ax = fig.add_axes([0.324, 0.225, 0.252, 0.57], facecolor="none")
        ax.set_ylim(-0.5, 5.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.grid(axis="x", color="#D6E0E6", lw=0.6)
        ax.axvline(0, color=GRAY, lw=1, ls=(0, (4, 3)))
        ax.margins(x=0.095)
        for y, pair in enumerate(reversed(ROWS)):
            _row(fig, ax, y, pair, data[pair])
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    ms=4,
                    ls="",
                    color="#788F9D",
                    label="Blocks 0–5, top to bottom",
                ),
                Line2D([], [], color=INK, marker="D", ls="", ms=5, label="Mean"),
                Line2D(
                    [], [], color=BLUE, lw=2, label="Paired t interval across blocks"
                ),
                Line2D([], [], color=ORANGE, lw=2, label="Paired table bootstrap"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.113),
            ncols=4,
            frameon=False,
            fontsize=9.5,
            columnspacing=1.5,
            handletextpad=0.6,
        )
        for y, text in (
            (
                0.088,
                "Naming gap = score naming the claimed winner − score naming the alternative. Score = log P(YES) − log P(NO).",
            ),
            (
                0.057,
                "Wish advantage = change in the gap from 50% to 90% reliability for wishes minus that for mentions.",
            ),
            (
                0.026,
                "Interaction = wish advantage after wish training minus that after mention training. Intervals vary blocks or tables separately.",
            ),
        ):
            fig.text(0.03, y, text, size=9.2, color=GRAY)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "transfer.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "transfer.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    plot(args.source, args.out)
