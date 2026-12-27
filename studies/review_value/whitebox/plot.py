"""Render the public development summary using aggregate CSVs only."""

import argparse
import io
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .verify import HERE, TASKS, table, verify
from .worker import save

INK = "#112C3B"
TEXT = "#435C68"
RULE = "#D7E1E4"
MARKER = {"tabfact": "o", "boolq": "^", "mean": "D"}
COLOR = {"tabfact": "#026C64", "boolq": "#A03D1F", "mean": INK}


def label(fig, x, y, text, size=10, color=TEXT, **kwargs):
    fig.text(x, y, text, ha="left", va="top", fontsize=size, color=color, **kwargs)


def axis(fig, x, width):
    a = fig.add_axes([x, 0.265, width, 0.46])
    a.set_axisbelow(True)
    a.tick_params(axis="both", length=0, pad=6, labelsize=9, color=TEXT, labelcolor=TEXT)
    a.spines[["top", "right", "left"]].set_visible(False)
    a.spines["bottom"].set_color(RULE)
    return a


def curves(ax, rows, measure):
    for task in TASKS:
        for key, style in (("varying_text", "-"), ("split", (0, (3, 2)))):
            x = np.arange(1, 37)
            y = [float(rows[task, key, str(k)][measure]) for k in x]
            ax.plot(
                x,
                y,
                color=COLOR[task],
                lw=1.7,
                linestyle=style,
                marker=MARKER[task],
                markersize=3.8,
                markevery=(3 if task == "tabfact" else 5, 7),
            )
            ax.scatter(
                [36], [y[-1]], s=22, marker=MARKER[task], color=COLOR[task], zorder=6, clip_on=False
            )
    ax.set_xticks([1, 6, 12, 18, 24, 30, 36])
    ax.set_xlim(1, 36)
    ax.set_xlabel("Decoder block", fontsize=10, labelpad=7, color=TEXT)
    ax.grid(axis="y", color=RULE, lw=0.7)
    if measure == "cosine_1":
        low = min(ax.get_ylim()[0], 0.875)
        ax.set_ylim(max(-1, np.floor(low * 40) / 40), 1.002)
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    else:
        ax.set_ylim(-0.02, 1.005)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def gains(ax, rows):
    items = [
        ("final_vs_confidence", "Final vs baseline"),
        ("final_vs_midpoint", "Final vs midpoint"),
        ("final_vs_prompt", "Final vs prompt"),
        ("geometry_vs_confidence", "Variation vs baseline"),
    ]
    for j, (contrast, _) in enumerate(items):
        if j % 2 == 1:
            ax.axhspan(j - 0.5, j + 0.5, color="#F2F6F7", zorder=0)
        for task, delta in zip((*TASKS, "mean"), (-0.225, 0, 0.225), strict=True):
            d = rows[task, "unanimous", contrast]
            x, lo, hi = [1000 * float(d[k]) for k in ("mean", "low", "high")]
            y = j + delta
            ax.plot([lo, hi], [y, y], color=COLOR[task], lw=1.5)
            ax.scatter(
                [x],
                [y],
                s=32 if task == "mean" else 25,
                marker=MARKER[task],
                zorder=5,
                edgecolor="white",
                linewidth=0.55,
                facecolor=COLOR[task],
            )
    ax.axvline(0, lw=1.0, c=INK, zorder=1)
    ax.set_yticks(np.arange(len(items)), labels=[v for _, v in items])
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlabel("Reduction in Brier loss × 1,000", fontsize=10, labelpad=7, color=TEXT)
    ax.set_xticks(np.arange(-1, 7))
    ax.grid(axis="x", color=RULE, lw=0.7)


def draw(source, out):
    verify(source)
    layers = table(source, "layers", "corpus", "stratum", "layer")
    gain = table(source, "gain", "corpus", "stratum", "contrast")
    n = sum(int(layers[t, "varying_text", "1"]["n"]) for t in TASKS)
    k = sum(int(layers[t, "split", "1"]["n"]) for t in TASKS)
    m = int(gain["mean", "unanimous", "final_vs_confidence"]["n"])
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(14.2, 6.05))
    axes = [axis(fig, x, width) for x, width in ((0.062, 0.222), (0.348, 0.223), (0.747, 0.221))]
    label(
        fig, 0.037, 0.977, "QWEN3-8B    /    DEVELOPMENT REPLAY", 9, COLOR["tabfact"], weight="bold"
    )
    label(fig, 0.037, 0.938, "Three drafts at the point of decision", 20, INK, weight="bold")
    legend = [
        Line2D([], [], marker="o", linestyle="", color=COLOR["tabfact"], label="TabFact"),
        Line2D([], [], marker="^", linestyle="", color=COLOR["boolq"], label="BoolQ"),
        Line2D([], [], marker="D", markersize=5, linestyle="", color=INK, label="Equal-task mean"),
    ]
    fig.legend(
        handles=legend,
        frameon=False,
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.952),
        fontsize=10,
        labelcolor=TEXT,
        columnspacing=1.45,
        handletextpad=0.15,
    )
    for x, title in (
        (0.037, "A    Hidden-state similarity"),
        (0.315, "B    Opposite preferences"),
        (0.609, "C    Predicting unanimous errors"),
    ):
        label(fig, x, 0.831, title, 12, INK, weight="bold")
    label(fig, 0.037, 0.787, "Mean pairwise cosine", 9.3)
    label(fig, 0.315, 0.787, "Share with both signs of the YES–NO margin", 9.3)
    label(fig, 0.609, 0.787, f"Held-out unanimous triples (n = {m:,})", 9.3)
    curves(axes[0], layers, "cosine_1")
    curves(axes[1], layers, "conflict")
    gains(axes[2], gain)
    styles = [
        Line2D([], [], c=INK, lw=2, label="Unanimous verdicts, varying text"),
        Line2D([], [], c=INK, lw=2, linestyle=(0, (3, 2)), label="2–1 split"),
    ]
    fig.legend(
        handles=styles,
        frameon=False,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.03, 0.082),
        fontsize=9.5,
        labelcolor=INK,
        columnspacing=2,
    )
    label(
        fig,
        0.037,
        0.073,
        f"A–B use pre-verdict states from {n:,} varying-text unanimous triples and {k:,} splits.",
        9.0,
    )
    label(
        fig,
        0.609,
        0.122,
        "Positive values favor the first model. Bars are paired 95% intervals.",
        9.0,
    )
    label(
        fig,
        0.609,
        0.073,
        "The baseline uses the text and output confidence of all three drafts.",
        9.0,
    )
    for ext, metadata in (("pdf", {"CreationDate": None, "ModDate": None}), ("png", {})):
        data = io.BytesIO()
        fig.savefig(data, format=ext, dpi=300, metadata=metadata)
        save(out / ("replay." + ext), data.getvalue())
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "results")
    args = cli.parse_args()
    draw(HERE / "results", args.out)
