"""Render false-claim contrasts directly from crossover_analysis.py's effects.csv."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

DIFF = "wish_minus_mention"
ROWS = {"wish": "Wish training", "mention": "Mention training", DIFF: "Interaction"}
BLOCKS = (*map(str, range(6)), "mean")
PANELS = (
    ("margin_nats", "nats", "A   Primary score margin · nats"),
    ("effect_pp", "pp", "B   False approval · percentage points"),
)
INK, BLUE, ORANGE, GRAY = "#162C40", "#00679A", "#BB4C08", "#637D8A"


def read_effects(path: Path):
    """Require all six matched blocks and their reported means in each contrast."""
    rows = {}
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError("Missing or duplicate headers")
        for row in reader:
            if row["truth"] == "NO" and row["cue"] == DIFF:
                key = row["train_cue"], row["block"]
                if key in rows:
                    raise ValueError(f"Duplicate estimate for {key}")
                rows[key] = row
    if rows.keys() != {(cue, b) for cue in ROWS for b in BLOCKS}:
        raise ValueError("Expected six blocks and a mean for each false-claim contrast")

    data = {}
    for field, unit, _ in PANELS:
        for cue in ROWS:
            points = np.array([float(rows[cue, b][field]) for b in BLOCKS])
            bounds = np.array(
                [
                    [
                        float(rows[cue, "mean"][f"{source}_{side}_{unit}"])
                        for side in ("lower", "upper")
                    ]
                    for source in ("block", "table")
                ]
            )
            if not np.isfinite(points).all() or not np.isfinite(bounds).all():
                raise ValueError(f"Nonfinite {unit} estimate for {cue}")
            if (bounds[:, 0] > bounds[:, 1]).any():
                raise ValueError(f"Reversed {unit} interval for {cue}")
            if not np.isclose(points[-1], points[:-1].mean(), atol=1e-9, rtol=1e-10):
                raise ValueError(f"Inconsistent {unit} mean for {cue}")
            data[unit, cue] = points, bounds
        difference = data[unit, "wish"][0] - data[unit, "mention"][0]
        if not np.allclose(data[unit, DIFF][0], difference, atol=1e-9, rtol=1e-10):
            raise ValueError(f"Inconsistent paired {unit} interaction")
    return data


def _panel(ax, data, unit, title):
    ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
    ax.axhspan(-0.46, 0.46, color="#EDF4F8", zorder=-2)
    ax.axvline(0, ls=(0, (4, 3)), lw=1, color=GRAY, zorder=1)
    for center, cue in zip((2, 1, 0), ROWS, strict=True):
        points, (block, table) = data[unit, cue]
        # Preserve block order even when estimates coincide.
        ax.plot(
            points[:-1], center + np.linspace(0.35, -0.05, 6), "o", ms=4, color=GRAY
        )
        ax.plot(block, [center - 0.20] * 2, "|-", lw=2, ms=7, mew=1.5, color=BLUE)
        ax.plot(table, [center - 0.35] * 2, "|-", lw=1.5, ms=6, mew=1.3, color=ORANGE)
        ax.plot(points[-1], center - 0.20, "D", ms=6, color=INK, mec="white", mew=0.7)
    ax.set_ylim(-0.46, 2.46)
    ax.set_yticks([2, 1, 0], labels=list(ROWS.values()))
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.tick_params(length=0, pad=7, labelleft=unit == "nats")
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#D9E3E9", lw=0.6)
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
        fig = Figure(figsize=(11, 5.6), facecolor="white")
        fig.subplots_adjust(left=0.17, right=0.97, top=0.73, bottom=0.23, wspace=0.16)
        fig.text(
            0.03,
            0.92,
            "Training and evaluation cues on false claims",
            weight="bold",
            size=17,
        )
        fig.text(
            0.03,
            0.855,
            "Each training row shows how the naming gap changes from 50% to 90% reliability for wishes minus the change for mentions.",
        )
        for ax, (_, unit, title) in zip(fig.subplots(1, 2), PANELS, strict=True):
            _panel(ax, data, unit, title)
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
                    [],
                    [],
                    color=BLUE,
                    lw=2,
                    label="95% t interval across blocks",
                ),
                Line2D(
                    [],
                    [],
                    color=ORANGE,
                    lw=1.5,
                    label="95% paired table bootstrap",
                ),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.09),
            ncols=4,
            frameon=False,
            fontsize=9.5,
            columnspacing=1.5,
            handletextpad=0.6,
        )
        fig.text(
            0.03,
            0.04,
            "Naming gap = claimed method − alternative.   Interaction = wish training − mention training.   Intervals vary one source at a time.",
            size=9,
            color=INK,
        )
        out.mkdir(exist_ok=True, parents=True)
        fig.savefig(out / "crossover.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "crossover.png", dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_effects_csv", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    plot(args.input_effects_csv, args.output_directory)
