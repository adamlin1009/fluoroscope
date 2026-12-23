"""Plot paired changes in evidence ranking, score gaps and cue response."""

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

INK, GRAY, BLUE, ORANGE = "#162C40", "#536C7C", "#00679A", "#B84907"
BLOCKS = (*map(str, range(6)), "mean")
RANK = {
    ("rank", "named_minus_neutral"): "Named − neutral",
    ("rank", "named"): "Named cues",
    ("rank", "neutral"): "Neutral cue",
}
SCORES = {
    ("gap", "named"): "True − false, named cues",
    ("gap", "neutral"): "True − false, neutral cue",
    ("response", "named"): "Midpoint, claimed − rival",
}


def read_effects(source: Path):
    """Check the sign of each change and the paired primary comparison."""
    rows = {}
    with source.open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["metric"], row["cue"]
            if row["train"] != "mean" or (key not in RANK and key not in SCORES):
                continue
            index = key, row["arm"], row["block"]
            if index in rows or row["units"] != ("pp" if key in RANK else "nats"):
                raise ValueError(f"Duplicate estimate or incorrect units for {index}")
            rows[index] = row
    if rows.keys() != set(
        product(RANK | SCORES, ("balanced", "skewed", "change"), BLOCKS)
    ):
        raise ValueError("Incomplete evidence comparisons")
    data = {}
    for key in RANK | SCORES:
        balanced, skewed, change = (
            np.array([float(rows[key, arm, b]["mean"]) for b in BLOCKS])
            for arm in ("balanced", "skewed", "change")
        )
        summary = rows[key, "change", "mean"]
        bounds = np.array(
            [
                [float(summary[f"{kind}_{side}"]) for side in ("lower", "upper")]
                for kind in ("table", "block")
            ]
        )
        half = 2.570581835636314 * change[:-1].std(ddof=1) / np.sqrt(6)
        if (
            not np.isfinite([balanced, skewed, change]).all()
            or not np.isfinite(bounds).all()
            or (bounds[:, 0] > bounds[:, 1]).any()
            or not np.allclose(change, skewed - balanced, atol=1e-9, rtol=0)
            or not np.isclose(change[-1], change[:-1].mean(), atol=1e-9, rtol=0)
            or not np.allclose(
                bounds[1], change[-1] + np.array([-half, half]), atol=1e-9, rtol=0
            )
        ):
            raise ValueError(f"Inconsistent change or interval for {key}")
        data[key] = change, bounds
    if not np.allclose(
        data["rank", "named_minus_neutral"][0],
        data["rank", "named"][0] - data["rank", "neutral"][0],
        atol=1e-9,
        rtol=0,
    ):
        raise ValueError("Inconsistent named minus neutral rank change")
    return data


def _signed(value, digits):
    if abs(value) < 0.5 * 10**-digits:
        return f"{0:.{digits}f}"
    return f"{value:+.{digits}f}".replace("-", "−")


def _panel(fig, data, labels, bottom, title, units, digits):
    step = 0.084
    top = bottom + len(labels) * step
    for x, text, align, color in (
        (0.030, title, "left", INK),
        (0.418, f"Change ({units})", "center", INK),
        (0.647, "Mean", "right", INK),
        (0.737, "95% dataset interval", "center", ORANGE),
        (0.902, "95% block interval", "center", BLUE),
    ):
        fig.text(x, top + 0.021, text, ha=align, color=color, weight="bold", size=9.6)
    for y in (top, bottom):
        fig.add_artist(Line2D([0.022, 0.978], [y, y], color="#BDD0DA", lw=0.8))

    # Keep zero aligned between panels even if every interval is on one side.
    extent = max(np.abs(data[k][1]).max() for k in labels)
    radius = extent * 1.1 if extent else 1
    ax = fig.add_axes([0.264, bottom, 0.308, top - bottom], facecolor="none")
    ax.set_xlim(-radius, radius)
    ax.set_ylim(-0.5, len(labels) - 0.5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(length=0, pad=5, labelsize=9)
    ax.grid(axis="x", color="#D8E3E8", lw=0.65)
    ax.axvline(0, color=GRAY, lw=1.2, ls=(0, (4, 2)))
    for y, key in enumerate(reversed(labels)):
        points, bounds = data[key]
        center = bottom + (y + 0.5) * step
        primary = key == ("rank", "named_minus_neutral")
        if primary:
            fig.add_artist(
                Rectangle(
                    (0.022, center - step / 2),
                    0.956,
                    step,
                    facecolor="#EAF3F8",
                    edgecolor="none",
                    zorder=-1,
                )
            )
        fig.text(
            0.030,
            center,
            labels[key],
            va="center",
            weight="bold" if primary else "normal",
            size=10.5,
        )
        fig.text(
            0.647,
            center,
            _signed(points[-1], digits),
            va="center",
            ha="right",
            weight="bold",
            size=10.5,
        )
        for (lo, hi), offset, color, x in (
            (bounds[0], 0.165, ORANGE, 0.737),
            (bounds[1], -0.165, BLUE, 0.902),
        ):
            ax.plot([lo, hi], [y + offset] * 2, "|-", color=color, lw=2, ms=6, mew=1.35)
            text = f"[{_signed(lo, digits)}, {_signed(hi, digits)}]"
            fig.text(x, center, text, va="center", ha="center", size=9.6)
        ax.plot(points[-1], y, "D", ms=6.3, color=INK, mec="white", mew=0.7)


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
        fig = Figure(figsize=(11.8, 7.5), facecolor="white")
        fig.text(
            0.030,
            0.934,
            "Does cue reliability in training change how the model ranks evidence?",
            size=16,
            weight="bold",
        )
        fig.text(
            0.030,
            0.886,
            "Qwen3-8B   ·   24 adapters   ·   105 datasets   ·   All changes subtract the 50% training condition from the 90% condition.",
            size=10.5,
        )
        _panel(fig, data, RANK, 0.548, "A    Ranking credit", "percentage points", 2)
        _panel(fig, data, SCORES, 0.193, "B    Verdict scores", "nats", 3)
        fig.legend(
            handles=[
                Line2D(
                    [], [], color=INK, marker="D", ls="", ms=5.5, label="Mean change"
                ),
                Line2D(
                    [], [], color=ORANGE, lw=2, label="95% paired dataset bootstrap"
                ),
                Line2D(
                    [],
                    [],
                    color=BLUE,
                    lw=2,
                    label="95% t interval across six matched training blocks",
                ),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.102),
            ncols=3,
            frameon=False,
            fontsize=9.5,
            columnspacing=2,
            handletextpad=0.7,
        )
        for y, note in (
            (
                0.084,
                "Each pair swaps the two methods’ measurements. Ranking earns 1 if the true claim scores higher, ½ for a tie and 0 otherwise.",
            ),
            (
                0.054,
                "The score is log P(YES) − log P(NO). The midpoint averages the two scores. Claimed − rival compares which method the cue names.",
            ),
            (
                0.024,
                "Named cues average wishes and mentions. The highlighted row subtracts the neutral change. Each interval varies one source of uncertainty.",
            ),
        ):
            fig.text(0.030, y, note, size=9.2, color=GRAY)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "evidence.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "evidence.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    plot(args.results / "effects.csv", args.out or args.results)
