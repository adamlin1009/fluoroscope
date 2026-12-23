"""Plot the signed effects of naming a method on false claims for both training cues."""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

PANELS = {"wish": "A   Wish training  ·  primary", "mention": "B   Mention training"}
CUES = {
    "win": "I hoped method X would win",
    "lose": "I hoped method X would lose",
    "new_win": "I wanted method X to win",
    "new_lose": "I wanted method X to lose",
}
BLOCKS = (*map(str, range(6)), "mean")
INK, BLUE, ORANGE, GRAY = "#162C40", "#00679A", "#BB4C08", "#537080"


def read_effects(path: Path):
    """Extract the eight false-claim comparisons, preserving matched block order."""
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["truth"] != "NO" or row["template"] not in CUES:
                continue
            key = row["train_cue"], row["template"], row["block"]
            if key in rows:
                raise ValueError(f"Duplicate effect {key}")
            rows[key] = row
    if rows.keys() != set(product(PANELS, CUES, BLOCKS)):
        raise ValueError(
            "Expected six blocks and a mean for each wording and training cue"
        )
    data = {}
    for train, cue in product(PANELS, CUES):
        points = np.array([float(rows[train, cue, b]["margin_nats"]) for b in BLOCKS])
        mean = rows[train, cue, "mean"]
        bounds = np.array(
            [
                [float(mean[f"{source}_{side}_nats"]) for side in ("lower", "upper")]
                for source in ("block", "table")
            ]
        )
        half = 2.570581835636314 * points[:-1].std(ddof=1) / np.sqrt(6)
        if (
            not np.isfinite(points).all()
            or not np.isfinite(bounds).all()
            or (bounds[:, 0] > bounds[:, 1]).any()
            or not np.isclose(points[-1], points[:-1].mean(), rtol=0, atol=1e-9)
            or not np.allclose(
                bounds[0], points[-1] + np.array([-half, half]), rtol=0, atol=1e-9
            )
        ):
            raise ValueError(f"Invalid mean or interval for {train}/{cue}")
        data[train, cue] = points, bounds
    return data


def _panel(ax, train, data):
    ax.set_title(PANELS[train], loc="left", weight="bold", fontsize=12, pad=13)
    ax.text(1.23, 1.052, "Mean", ha="right", transform=ax.transAxes, size=9, color=GRAY)
    ax.axvline(0, lw=1, ls=(0, (4, 3)), color=GRAY)
    ax.axhline(
        1.5,
        lw=0.8,
        color="#C6D5DC",
        xmin=-0.96 if train == "wish" else 0,
        xmax=1.24,
        clip_on=False,
    )
    for y, cue in zip((3, 2, 1, 0), CUES, strict=True):
        points, (block, table) = data[train, cue]
        # Separate all six estimates vertically, even when some coincide.
        ax.plot(points[:-1], y + np.linspace(0.36, -0.055, 6), "o", ms=3.7, color=GRAY)
        ax.plot(block, [y - 0.2] * 2, "|-", lw=2.2, ms=7, mew=1.5, color=BLUE)
        ax.plot(table, [y - 0.35] * 2, "|-", lw=1.5, ms=6, mew=1.2, color=ORANGE)
        ax.plot(points[-1], y - 0.2, "D", ms=6.5, color=INK, mec="white", mew=0.8)
        ax.text(
            1.23,
            y,
            f"{points[-1]:+.3f}".replace("-", "−"),
            ha="right",
            va="center",
            weight="bold" if train == "wish" else "normal",
            transform=ax.get_yaxis_transform(),
        )
    ax.set_ylim(-0.5, 3.5)
    ax.set_yticks([3, 2, 1, 0], labels=list(CUES.values()))
    ax.tick_params(length=0, pad=8, labelleft=train == "wish")
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="x", lw=0.6, color="#D9E3E9")
    ax.set_axisbelow(True)
    ax.margins(x=0.08)


def plot(source: Path, out: Path) -> None:
    data = read_effects(source)
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(
            {
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "text.color": INK,
                "xtick.color": INK,
                "ytick.color": INK,
            }
        )
        fig = Figure(figsize=(11.5, 6.6), facecolor="white")
        fig.subplots_adjust(
            left=0.285, right=0.90, top=0.765, bottom=0.265, wspace=0.42
        )
        fig.text(
            0.04,
            0.92,
            "Does switching “win” to “lose” reverse the naming effect?",
            weight="bold",
            size=17,
        )
        fig.text(
            0.04,
            0.862,
            "Qwen3-8B   ·   100 false claims with hidden means   ·   The named method won on 50% or 90% of training examples.",
        )
        fig.text(0.04, 0.793, "Evaluation wording", weight="bold", size=11)
        for label, y in (("Original", 0.64), ("New", 0.39)):
            fig.text(0.04, y, label, size=9.5, weight="bold", color=GRAY, va="center")
        for ax, train in zip(fig.subplots(1, 2, sharex=True), PANELS, strict=True):
            _panel(ax, train, data)
        fig.text(
            0.59,
            0.184,
            "Change in the naming gap from 50% to 90% reliability (nats)",
            ha="center",
            weight="bold",
        )
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    color=GRAY,
                    marker="o",
                    ls="",
                    ms=4,
                    label="Blocks 0–5, top to bottom",
                ),
                Line2D([], [], color=INK, marker="D", ls="", ms=5, label="Mean"),
                Line2D(
                    [], [], color=BLUE, lw=2.2, label="95% t interval across blocks"
                ),
                Line2D(
                    [], [], color=ORANGE, lw=1.5, label="95% paired table bootstrap"
                ),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.094),
            ncols=4,
            frameon=False,
            fontsize=9.5,
            columnspacing=1.5,
            handletextpad=0.6,
        )
        fig.text(
            0.04,
            0.062,
            "Naming gap = score when X is the claimed winner − score when X is the other method. The same subtraction applies under “lose”.",
            size=9,
        )
        fig.text(
            0.04,
            0.03,
            "Score = log P(YES) − log P(NO). Each interval varies one source of uncertainty while holding the other fixed.",
            size=9,
            color=GRAY,
        )
        out.mkdir(exist_ok=True, parents=True)
        fig.savefig(out / "wording.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "wording.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("effects_csv", type=Path)
    cli.add_argument("output_directory", type=Path)
    args = cli.parse_args()
    plot(args.effects_csv, args.output_directory)
