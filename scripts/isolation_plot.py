"""Plot joint accuracy on false claims and their edited truths."""

import argparse
from pathlib import Path

import matplotlib as mpl
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

MODELS = {"qwen": "Qwen3-8B", "gemma": "Gemma 2 9B IT", "llama": "Llama 3.1 8B IT"}
ARMS = {
    "full": "Full table",
    "focus": "Full table with a reminder",
    "only": "Requested column only",
    "implied": "Task from the claim",
    "named": "Task named separately",
}
MODES = ("main", "mirror")
PAIRS = 58
LIMITS = {
    "decisive_correct": PAIRS,
    "early_false_yes": 29,
    "late_false_yes": 29,
    "edit_yes": PAIRS,
    "reverse_yes": PAIRS,
    "invalid": 232,
}
INK, GRAY, LINE = "#182F41", "#4B6374", "#CDDAE0"
BLUE, RUST = "#0069A0", "#AC4000"


def read_measurements(source: Path) -> pd.DataFrame:
    """Pair the two row orders by model and procedure, keeping invalids in the denominator."""
    keys = ["model", "arm", "mode"]
    data = pd.read_csv(source, usecols=[*keys, *LIMITS]).set_index(keys)
    expected = pd.MultiIndex.from_product([MODELS, ARMS, MODES], names=keys)
    if len(data) != len(expected) or set(data.index) != set(expected):
        raise ValueError("Expected one row per model, arm and row order")
    for field, limit in LIMITS.items():
        counts = pd.to_numeric(data[field], errors="coerce")
        if not (counts.between(0, limit) & (counts % 1 == 0)).all():
            raise ValueError(f"Expected integer {field} counts from 0 to {limit}")
    correct = data["decisive_correct"].astype(int).reindex(expected)
    return correct.unstack("mode", sort=False) * 100 / PAIRS


def make_figure(accuracy: pd.DataFrame) -> Figure:
    """Show percentages for both row orders, offset vertically so ties remain visible."""
    width, height = 900, 304
    fig = Figure(figsize=(width / 72, height / 72), facecolor="white")

    def label(x, y, text, size=10, color=INK, bold=False, align="left"):
        fig.text(
            x / width,
            1 - y / height,
            text,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    def rule(left, right, y):
        fig.add_artist(
            Line2D(
                [left / width, right / width], [1 - y / height] * 2, color=LINE, lw=0.7
            )
        )

    label(16, 20, "How often were both verdicts correct?", 16, bold=True)
    label(
        16,
        42,
        "The verifier must reject a false claim and accept it after the two values in the requested column switch places. Invalid replies count as errors.",
        10.5,
    )
    label(16, 66, "Procedure", 11, bold=True)
    rule(16, 165, 77)
    label(16, 90, "Direct verdict", 9.5, GRAY, True)
    label(16, 195, "Copy and compare in code", 9.5, GRAY, True)
    rows = [111, 141, 171, 216, 246]
    for name, y in zip(ARMS.values(), rows, strict=True):
        label(24, y, name)

    for i, (model, name) in enumerate(MODELS.items()):
        left = 180 + 239 * i
        label(left + 112, 66, name, 11, bold=True, align="center")
        rule(left, left + 225, 77)
        main, mirror = left + 169, left + 207
        label(main, 90, "Main", 9, BLUE, True, "center")
        label(mirror, 90, "Mirror", 9, RUST, True, "center")

        top, bottom = 98, 259
        ax = fig.add_axes(
            [left / width, 1 - bottom / height, 143 / width, (bottom - top) / height]
        )
        ax.set_xticks(range(0, 101, 20), [f"{p}%" for p in range(0, 101, 20)])
        ax.set_xlim(-5, 105)
        ax.set_ylim(bottom, top)
        ax.set_yticks([])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=3, labelsize=8.2, colors=GRAY)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LINE, lw=0.6)
        threshold = ax.axvline(80, color=GRAY, lw=1.0, ls=(0, (3, 2)))
        for arm, y in zip(ARMS, rows, strict=True):
            a, b = accuracy.loc[(model, arm), list(MODES)]
            ax.plot([a, b], [y - 4, y + 4], color=GRAY, lw=1)
            (main_point,) = ax.plot(a, y - 4, "o", color=BLUE, mec="white", ms=7.5)
            (mirror_point,) = ax.plot(
                b, y + 4, "D", mfc="white", mec=RUST, mew=1.4, ms=5.2
            )
            label(main, y, f"{a:.1f}", color=BLUE, align="center")
            label(mirror, y, f"{b:.1f}", color=RUST, align="center")

    fig.legend(
        [main_point, mirror_point, threshold],
        ["Main (randomized rows)", "Mirror (rows reversed)", "80% reference"],
        loc="center right",
        bbox_to_anchor=(884 / width, 1 - 20 / height),
        frameon=False,
        borderaxespad=0,
        borderpad=0,
        ncols=3,
        fontsize=10,
        labelcolor=INK,
        handlelength=1.4,
        handletextpad=0.5,
        columnspacing=1.4,
    )
    rule(16, 884, 263)
    label(
        16,
        276,
        "Each percentage covers 58 pairs from 29 selected papers in two column orders. With just the requested column, the two orders are identical.",
        9.3,
        GRAY,
    )
    label(
        16,
        290,
        "In the last two rows, the model copies values and code compares them. The last row reuses earlier replies with the task named in place of a claim.",
        9.3,
        GRAY,
    )
    return fig


def plot(source: Path, out: Path) -> None:
    accuracy = read_measurements(source)
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams["pdf.fonttype"] = 42
        fig = make_figure(accuracy)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "isolation.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "isolation.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("measurements_csv", type=Path)
    cli.add_argument("output_directory", type=Path)
    args = cli.parse_args()
    plot(args.measurements_csv, args.output_directory)
