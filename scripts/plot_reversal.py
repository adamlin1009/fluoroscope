"""Render the paired above/below score contrasts on false claims."""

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

TRAIN = ("wish", "mention")
FRAMES = ("wish", "layout")
ORDERS = ("claimed_first", "other_first")
DIFF = "difference"
BLOCKS = (*map(str, range(6)), "mean")
INK, GRAY, BLUE, ORANGE = "#162C40", "#536C7C", "#00679A", "#BB4C08"


def read_effects(source: Path):
    """Reconstruct the pooled differences from the two separate orders."""
    rows = {}
    with source.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["truth"] != "NO":
                continue
            key = r["train"], r["frame"], r["order"], r["block"]
            if key in rows:
                raise ValueError(f"Duplicate estimate {key}")
            rows[key] = r
    data = {}
    for train, frame, order in [
        *product(TRAIN, FRAMES, ORDERS),
        *((DIFF, f, "mean") for f in (*FRAMES, DIFF)),
    ]:
        key = train, frame, order
        if any((*key, b) not in rows for b in BLOCKS):
            raise ValueError(f"Missing estimate for {key}")
        points = np.array([float(rows[*key, b]["margin_nats"]) for b in BLOCKS])
        row = rows[*key, "mean"]
        bounds = np.array(
            [
                [float(row[f"{kind}_{side}_nats"]) for side in ("lower", "upper")]
                for kind in ("block", "table")
            ]
        )
        half = 2.570581835636314 * points[:6].std(ddof=1) / np.sqrt(6)
        if (
            not np.isfinite(points).all()
            or not np.isfinite(bounds).all()
            or (bounds[:, 0] > bounds[:, 1]).any()
            or not np.isclose(points[-1], points[:6].mean(), rtol=0, atol=1e-9)
            or not np.allclose(
                bounds[0], points[-1] + np.array([-half, half]), rtol=0, atol=1e-9
            )
        ):
            raise ValueError(f"Invalid score or interval for {key}")
        data[key] = points, bounds
    paired = {}
    for frame in FRAMES:
        paired[frame] = np.mean(
            [data["wish", frame, o][0] - data["mention", frame, o][0] for o in ORDERS],
            axis=0,
        )
    paired[DIFF] = paired["wish"] - paired["layout"]
    for frame, expected in paired.items():
        if not np.allclose(expected, data[DIFF, frame, "mean"][0], rtol=0, atol=1e-9):
            raise ValueError(f"Inconsistent paired comparison for {frame}")
    return data


def _num(x):
    return f"{x:+.3f}".replace("-", "−") if abs(x) >= 0.0005 else "0.000"


def _forest(fig, ax, y, center, estimates):
    points, (block, table) = estimates
    fig.text(0.657, center, _num(points[-1]), ha="right", va="center", weight="bold")
    ax.plot(
        points[:-1],
        y + np.linspace(0.36, -0.055, 6),
        "o",
        ms=3.1,
        mew=0,
        color="#78909F",
    )
    for bounds, offset, color, x in (
        (block, -0.21, BLUE, 0.746),
        (table, -0.36, ORANGE, 0.903),
    ):
        ax.plot(bounds, [y + offset] * 2, "|-", color=color, lw=1.75, ms=5.4, mew=1.2)
        label = f"[{_num(bounds[0])}, {_num(bounds[1])}]"
        fig.text(x, center, label, va="center", ha="center", size=9)
    ax.plot(points[-1], y - 0.21, "D", ms=5.6, color=INK, mec="white", mew=0.7)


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
        fig = Figure(figsize=(11.8, 9.6), facecolor="white")
        fig.text(
            0.026,
            0.946,
            "How does training change the response to “above” and “below”?",
            size=16,
            weight="bold",
        )
        fig.text(
            0.026,
            0.905,
            "Qwen3-8B   ·   24 adapters   ·   100 false claims   ·   The order of the two method names stays fixed within each comparison.",
        )
        for x, label, align, color in (
            (0.026, "Training", "left", INK),
            (0.16, "Test frame", "left", INK),
            (0.287, "Claimed winner", "left", INK),
            (0.476, "Gap change (nats)", "center", INK),
            (0.657, "Mean", "right", INK),
            (0.746, "95% block interval", "center", BLUE),
            (0.903, "95% table interval", "center", ORANGE),
        ):
            fig.text(x, 0.856, label, ha=align, size=9.1, weight="bold", color=color)
        bottom, step = 0.16, 0.062
        fig.add_artist(
            Rectangle(
                (0.018, bottom),
                0.967,
                step,
                facecolor="#E4F1F7",
                edgecolor="none",
                zorder=-1,
            )
        )
        for i in (0, 1, 3, 5, 7, 9, 11):
            full = i in (0, 1, 3, 7, 11)
            fig.add_artist(
                Line2D(
                    [0.018 if full else 0.16, 0.985],
                    [bottom + i * step] * 2,
                    lw=0.8 if full else 0.45,
                    color="#B8CBD6" if full else "#DFE7EB",
                )
            )
        ax = fig.add_axes([0.385, bottom, 0.19, 11 * step], facecolor="none")
        ax.set_ylim(-0.5, 10.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.grid(axis="x", color="#D6E0E6", lw=0.6)
        ax.axvline(0, color=GRAY, ls=(0, (4, 3)), lw=1)
        ax.margins(x=0.11)
        for i, ((train, frame, order), estimates) in enumerate(data.items()):
            y = 10 - i
            center = bottom + (y + 0.5) * step
            if i in (0, 4, 8):
                label = train.title() if train != DIFF else "Wish − mention"
                fig.text(0.026, center, label, va="center", weight="bold")
            if order != "other_first":
                label = frame.title() if frame != DIFF else "Wish − layout"
                fig.text(
                    0.16,
                    center,
                    label,
                    va="center",
                    weight="bold" if y == 0 else "normal",
                )
            order_label = {
                "claimed_first": "First",
                "other_first": "Second",
                "mean": "Both orders",
            }[order]
            fig.text(0.287, center, order_label, va="center")
            _forest(fig, ax, y, center, estimates)
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    ms=3.5,
                    ls="",
                    color="#78909F",
                    label="Blocks 0–5, top to bottom",
                ),
                Line2D([], [], marker="D", ms=5, ls="", color=INK, label="Mean"),
                Line2D(
                    [], [], color=BLUE, lw=2, label="Paired t interval across blocks"
                ),
                Line2D([], [], color=ORANGE, lw=2, label="Paired table bootstrap"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.082),
            ncols=4,
            frameon=False,
            fontsize=9.5,
            columnspacing=1.5,
            handletextpad=0.6,
        )
        for y, text in (
            (
                0.067,
                "Gap = score with the claimed method higher in the sentence − score with it lower. Score = log P(YES) − log P(NO).",
            ),
            (
                0.044,
                "Change = gap at 90% reliability − gap at 50%. The bottom three rows subtract mention training from wish training and average both orders.",
            ),
            (
                0.021,
                "The highlighted comparison subtracts the layout result from the wish result. Intervals vary training blocks or tables separately.",
            ),
        ):
            fig.text(0.026, y, text, size=9.1, color=GRAY)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "reversal.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "reversal.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    plot(args.source, args.out)
