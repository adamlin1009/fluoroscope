"""Render the locked turnover results and the illustration of development designs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator, PercentFormatter

from .run import RESULTS, verify_aggregate

OUT = RESULTS / "figures"
INK, LIGHT, RULE = "#152c45", "#506277", "#d5dee5"
CLAY, GOLD, BLUE, TEAL = "#b73c22", "#916106", "#135d9f", "#007464"
TASKS = ("gsm8k", "svamp", "gqa")
STYLES = {
    "bridge": ("Single link", CLAY, (0, (5, 2.3)), "s"),
    "iid_lean": ("Sparse sign", GOLD, "solid", "^"),
    "pairs_fit": ("Fitted pairs", BLUE, (0, (2, 1.8)), "D"),
    "iid_paired": ("Both panels", TEAL, "solid", "o"),
}


def setup():
    plt.rcParams.update(
        {
            "font.size": 8.6,
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.labelcolor": LIGHT,
            "axes.edgecolor": RULE,
            "axes.axisbelow": True,
            "axes.labelpad": 5,
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "xtick.color": LIGHT,
            "ytick.color": LIGHT,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "ytick.major.size": 0,
            "xtick.major.size": 2.5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "lines.solid_capstyle": "round",
            "axes.unicode_minus": True,
        }
    )


def data(name, **filters):
    with (RESULTS / (name + ".csv")).open() as f:
        return [
            r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())
        ]


def at(rows, **filters):
    (r,) = (r for r in rows if all(r[k] == v for k, v in filters.items()))
    return r


def decorate(fig, title, text):
    fig.text(0.04, 0.954, title, size=14, weight="bold", va="top")
    fig.text(0.04, 0.90, text, size=9.1, color=LIGHT, va="top")


def trace(rows, design, basis, metric):
    # Display the maximum over the two signs of the target and both tasks.
    bins = {}
    for row in rows:
        if (
            row["design"] == design
            and row["basis"] == basis
            and abs(float(row["delta"])) == 0.01
        ):
            bins.setdefault(int(row["budget"]), []).append(float(row[metric]))
    if len(bins) != 41 or any(len(v) != 4 for v in bins.values()):
        raise ValueError("incomplete display cells")
    x = sorted(bins)
    return np.array(x), [max(bins[k]) for k in x]


def decision():
    rows = data("curves/points")
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.5))
    fig.subplots_adjust(
        left=0.093, right=0.965, top=0.752, bottom=0.196, hspace=0.49, wspace=0.26
    )
    decorate(
        fig,
        "Audit cost and the risk of choosing the wrong panel",
        "Planning scenarios at ±10 wrong releases per 1,000 arrivals  ·  StrategyQA and MMLU",
    )
    for col, basis in enumerate(("calls", "price")):
        for row, metric in enumerate(("inconclusive", "wrong")):
            ax = axes[row, col]
            for method, (label, color, style, marker) in STYLES.items():
                x, y = trace(rows, method, basis, metric)
                ax.plot(
                    x,
                    y,
                    label=label,
                    color=color,
                    ls=style,
                    marker=marker,
                    markevery=(1 + list(STYLES).index(method) * 2, 10),
                    markersize=3.8,
                    lw=1.7,
                    zorder=4,
                )
            ax.set_title(
                ("A   " if col == 0 else "B   ") + "Inconclusive"
                if row == 0
                else ("C   " if col == 0 else "D   ") + "Wrong direction",
                loc="left",
                pad=7,
            )
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(NullLocator())
            if basis == "calls":
                ax.set_xticks(
                    [5000, 10000, 30000, 100000, 300000, 600000],
                    ["5k", "10k", "30k", "100k", "300k", "600k"],
                )
            else:
                ax.set_xticks(
                    [500, 1000, 3000, 10000, 30000, 100000],
                    ["500", "1k", "3k", "10k", "30k", "100k"],
                )
            if not row:
                ax.set_ylim(-0.002, 1.015)
                ax.set_yticks(np.arange(0, 1.01, 0.2))
            else:
                ax.set_ylim(-0.00005, 0.0123)
                ax.set_yticks(np.arange(0, 0.01201, 0.003))
            ax.set_xlim(x.min(), x.max())
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=row))
            ax.grid(axis="y", color=RULE, linewidth=0.6)
            if row:
                ax.set_xlabel(
                    "Model requests" if col == 0 else "Expected cost in review units"
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.031, 0.859),
        columnspacing=1.5,
        handlelength=3,
    )
    fig.text(
        0.04,
        0.099,
        "Each curve shows the largest probability across the two tasks and both directions. The two rows use different scales.",
        size=8.2,
        color=LIGHT,
    )
    fig.text(
        0.04,
        0.069,
        "Solid lines use exact 95% intervals, dashed lines nominal 96% normal intervals. A label costs 1 unit and a call costs 0.01.",
        size=8.2,
        color=LIGHT,
    )
    fig.text(
        0.04,
        0.039,
        "Both panels require six votes and labels on changed actions. The other designs use at most three votes and only handoff labels.",
        size=8.2,
        color=LIGHT,
    )
    return fig


def effects(ax, rows, indices, labels, colours, values=False):
    ax.axvline(0, lw=1, color=LIGHT)
    ax.grid(axis="x", color=RULE, lw=0.6)
    y = np.arange(len(labels))[::-1]
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", pad=6, labelcolor=INK)
    ax.set_ylim(-0.56, max(y) + 0.56)
    for i, key, color in zip(y, indices, colours, strict=True):
        r = at(rows, **key)
        x, lo, hi = [1000 * float(r[k]) for k in ("estimate", "low", "high")]
        ax.plot([lo, hi], [i, i], color=color, lw=1.65)
        ax.scatter(x, i, color=color, s=32, edgecolor="white", linewidth=0.65, zorder=3)
        if values:
            ax.annotate(
                f"{x:+.2f}".replace("-", "−"),
                (hi, i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                size=8,
                color=color,
                weight="bold",
                bbox={
                    "boxstyle": "square,pad=.12",
                    "facecolor": "white",
                    "edgecolor": "none",
                },
            )


def archive():
    labels = ("GSM8K", "SVAMP", "GQA")
    estimates = data("estimates", roster="turnover")
    sd = data("assignment", roster="turnover", budget="three", change="turnover")
    harm = data("protection/contributions", roster="turnover", task="gqa")
    fig, axes = plt.subplots(2, 2, figsize=(8.55, 6.0))
    fig.subplots_adjust(
        left=0.17, right=0.96, top=0.775, bottom=0.205, hspace=0.78, wspace=0.47
    )
    decorate(
        fig,
        "What an escalation audit can miss",
        "Full panel replacement on three ProEval tasks  ·  All rates and standard deviations per 1,000 inputs",
    )
    a, b, c, d = axes.ravel()
    a.set_title("A   New minus old errors", loc="left", pad=8)
    effects(
        a,
        estimates,
        [{"task": t, "metric": "delta"} for t in TASKS],
        labels,
        [INK] * 3,
        True,
    )
    a.set_xticks([-10, 0, 10, 20, 30])
    a.set_xlim(-13, 39)
    b.set_title("B   Assignment uncertainty", loc="left", pad=8)
    b.set_yticks([2, 1, 0], labels)
    b.tick_params(axis="y", pad=6, labelcolor=INK)
    b.grid(axis="x", lw=0.6, color=RULE)
    b.set(xlim=(0, 31), ylim=(-0.48, 2.48), xticks=[0, 5, 10, 15, 20, 25, 30])
    for method, offset in zip(
        ("bridge", "pairs_fit", "iid_paired"), (0.175, 0, -0.175), strict=True
    ):
        y = np.array([2, 1, 0]) + offset
        name, color, _, m = STYLES[method]
        x = [
            float(at(sd, task=t, design=method.removeprefix("iid_"))["exact_sd"]) * 1000
            for t in TASKS
        ]
        b.hlines(y, 0, x, lw=1, color=color)
        b.scatter(x, y, marker=m, color=color, s=19, label=name)
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.43, -0.18),
        frameon=False,
        ncol=3,
        handletextpad=0.1,
        columnspacing=0.6,
        fontsize=7.8,
        markerscale=0.86,
    )
    c.set_title("C   Audit exposure on GQA", loc="left", pad=9)
    keys = ["bridge", "pairs_fit", "lean"]
    effects(
        c,
        estimates,
        [{"task": "gqa", "metric": k + "_excess"} for k in keys],
        ["Single link", "Fitted pairs", "Sparse sign"],
        [CLAY, BLUE, GOLD],
        True,
    )
    c.set_xticks([0, 10, 20, 30, 40, 50])
    c.set_xlim(-3, 57)
    d.set_title("D   Where extra errors arise", loc="left", pad=9)
    effects(
        d,
        harm,
        [{"metric": m} for m in ("neither", "one", "both", "net")],
        ["Neither", "One", "Both", "Net"],
        [TEAL, TEAL, CLAY, INK],
        True,
    )
    d.set_xticks([-5, 0, 5, 10])
    d.set_xlim(-7, 14.1)
    for ax, label in [
        (a, "Wrong releases per 1,000 inputs"),
        (c, "Excess vs. matched endpoints"),
        (d, "Excess by original handoff status"),
    ]:
        ax.set_xlabel(label)
    fig.text(
        0.04,
        0.105,
        "A, C, D show full-record means and pointwise 95% source bootstrap intervals. B gives exact allocation SD at up to three calls",
        size=8.1,
        color=LIGHT,
    )
    fig.text(
        0.04,
        0.076,
        "per input on average. Pairing scores both panels on about half the groups. C compares each audit with redirecting its hybrid",
        size=8.1,
        color=LIGHT,
    )
    fig.text(
        0.04,
        0.047,
        "traffic equally to the endpoints. D uses GQA with 50% uniform hybrid traffic and separates cases by who would have referred.",
        size=8.1,
        color=LIGHT,
    )
    return fig


def render(out=OUT, preview=False):
    for folder in [RESULTS, RESULTS / "curves", RESULTS / "protection"]:
        verify_aggregate(folder)
    out.mkdir(exist_ok=True, parents=True)
    setup()
    for k, fn in (("decision_cost", decision), ("replacement", archive)):
        fig = fn()
        if preview:
            fig.savefig(out / (k + ".png"), dpi=130)
        else:
            fig.savefig(
                out / (k + ".pdf"), metadata={"CreationDate": None, "ModDate": None}
            )
            fig.savefig(out / (k + ".png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--preview", action="store_true")
    opts = parser.parse_args()
    if opts.preview and opts.out == OUT:
        parser.error("use --out for previews")
    render(opts.out, opts.preview)
