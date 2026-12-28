"""Figures regenerated from aggregate CSVs alone. All estimates are unscaled inputs."""

import argparse
import csv
from functools import cache
import hashlib
from pathlib import Path
import tempfile

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .build import PRIVATE, RESULTS
from .design import require

DARK = "#162e41"
SLATE = "#455f70"
BLUE = "#205a95"
RUST = "#b4491b"
TEAL = "#04746b"
GOLD = "#fbecd0"
LINE = "#d8e1e5"
PALE = "#eff5f5"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": DARK,
        "axes.labelcolor": DARK,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": LINE,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "figure.facecolor": "white",
    }
)


@cache
def rows(table):
    with (RESULTS / f"{table}.csv").open(encoding="utf8") as src:
        return list(csv.DictReader(src))


def choose(table, **tags):
    matches = [r for r in rows(table) if all(r[k] == v for k, v in tags.items())]
    require(len(matches) == 1, f"Ambiguous {table} {tags}")
    return matches[0]


def values(table, **tags):
    row = choose(table, **tags)
    return np.array([float(row[k]) * 1000 for k in ("estimate", "low", "high")])


def mark(value):
    if abs(value) < 0.005:
        return "0.00"
    return f"{value:+.2f}".replace("-", "−")


def top(fig, title, detail):
    fig.text(0.036, 0.922, title, size=17.5, weight="bold")
    fig.text(0.037, 0.865, detail, size=10.3, color=SLATE)


def base(ax, ticks, lim):
    ax.set_xlim(*lim)
    ax.set_xticks(ticks)
    ax.tick_params(labelsize=9.2, pad=6)
    ax.grid(True, axis="x", lw=0.65, color=LINE)
    ax.axvline(0, lw=1, color=SLATE, zorder=1)
    ax.set_yticks([])


def dot(ax, y, data, color, heavy=False):
    x, lo, hi = data
    require(ax.get_xlim()[0] <= lo and hi <= ax.get_xlim()[1], "Clipped interval")
    ax.plot([lo, hi], [y, y], color=color, lw=2 if heavy else 1.4, solid_capstyle="round")
    ax.scatter(
        x,
        y,
        marker="D" if heavy else "o",
        s=52 if heavy else 36,
        color=color,
        zorder=3,
        lw=0.7,
        edgecolor="white",
    )


def paired():
    fig = plt.figure(figsize=(12.1, 6.55))
    top(
        fig,
        "Majority yield and the risk of accepting unanimity",
        "A minus B per 1,000 valid writer splits. Both policies preserve every named pair’s exposure within each question.",
    )
    items = [
        ("All five tasks", "all", "both", "split", 10.6),
        ("Qwen", "all", "qwen", "split", 9.15),
        ("OLMo", "all", "olmo", "split", 8.15),
        ("TabFact", "tabfact", "both", "split", 6.7),
        ("BoolQ", "boolq", "both", "split", 5.7),
        ("SEM-TAB-FACTS", "semtab", "both", "split", 4.7),
        ("SciTail", "scitail", "both", "split", 3.7),
        ("RuleTaker", "ruletaker", "both", "split", 2.7),
        ("Complete grids", "all", "both", "complete", 1.25),
        ("Incomplete grids", "all", "both", "incomplete", 0.25),
    ]
    panels = [
        ("Correct majorities", "correct", BLUE, [-8, -4, 0, 4, 8, 12], (-8.6, 12.6)),
        ("Wrong unanimous decisions", "unsafe", RUST, [-4, -2, 0, 2, 4, 6], (-4.4, 6.4)),
        ("Unanimous decisions", "coverage", TEAL, [-6, -4, -2, 0, 2], (-6.45, 2.45)),
    ]
    for j, (title, metric, color, ticks, lim) in enumerate(panels):
        left = 0.186 + j * 0.274
        w = 0.207
        ax = fig.add_axes((left, 0.178, w, 0.572))
        base(ax, ticks, lim)
        ax.set_ylim(-0.35, 11.3)
        if j == 1:
            ax.axvspan(-1, 1, color=GOLD, lw=0, zorder=-5)
        ax.axhspan(9.98, 11.22, color=PALE, zorder=-6, lw=0)
        for cut in [9.875, 7.425, 1.975]:
            ax.axhline(cut, color=LINE, lw=0.7, zorder=-2)
        fig.text(left, 0.775, title, color=color, size=10.5, weight="bold")
        for label, task, wri, tag, y in items:
            vals = values(
                "contrasts",
                stage=tag,
                scope=task,
                writer=wri,
                format="natural",
                left="A",
                right="B",
                metric=metric,
            )
            first = label == items[0][0]
            dot(ax, y, vals, color, first)
            weight = "bold" if first else "normal"
            if j == 0:
                ax.text(
                    -0.725,
                    y,
                    label,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    weight=weight,
                    size=10.4 if first else 9.8,
                )
            ax.text(
                1.223,
                y,
                mark(vals[0]),
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                weight=weight,
                size=9.1,
                color=color,
            )
    fig.text(
        0.036,
        0.071,
        "The shaded region spans ±1 wrong unanimous decision per 1,000 splits. Each panel has its own scale.",
        size=9.4,
    )
    fig.text(
        0.036,
        0.033,
        "Bars show pointwise 95% intervals from 10,000 paired source resamples. The last two rows condition on grid completeness.",
        size=9.2,
        color=SLATE,
    )
    return fig


def cancellation():
    fig = plt.figure(figsize=(11.5, 5.95))
    top(
        fig,
        "Large shifts in both directions can leave a small net effect",
        "Changes in wrong unanimous decisions per 1,000 valid splits, including the original failure channel.",
    )
    meta = dict(writer="both", scope="all", format="natural")
    ax = fig.add_axes((0.26, 0.202, 0.585, 0.543))
    base(ax, [-12, -9, -6, -3, 0, 3, 6, 9, 12], (-13, 13))
    ax.set_ylim(-0.45, 9.1)
    d = [
        ("All splits", 8.5, "strata", "split"),
        ("Positive changes", 7.05, "movement", "positive_mass"),
        ("Negative changes", 6.05, "movement", "negative_mass"),
        ("Writer majority right", 4.65, "strata", "majority_right"),
        ("Writer majority wrong", 3.65, "strata", "majority_wrong"),
        ("All nine match drafts", 2.25, "strata", "exact_copy"),
        ("Any departure", 1.25, "strata", "noncopy"),
    ]
    ax.set_ylim(0.65, 9.18)
    ax.axhspan(7.92, 9.06, color=PALE, lw=0, zorder=-5)
    for level in [7.79, 5.35, 2.95]:
        ax.axhline(level, c=LINE, lw=0.7)
    for label, y, table, key in d:
        if table == "strata":
            v = values(table, **meta, subset=key, metric="unsafe")
        else:
            v = values(table, **meta, metric=key)
        color = DARK if key == "split" else RUST if v[0] > 0 else BLUE
        dot(ax, y, v, color, key == "split")
        font = "bold" if key == "split" else "normal"
        ax.text(
            -0.38, y, label, va="center", transform=ax.get_yaxis_transform(), weight=font, size=10.5
        )
        ax.text(
            1.13,
            y,
            mark(v[0]),
            va="center",
            ha="right",
            transform=ax.get_yaxis_transform(),
            weight="bold",
            color=color,
            size=10.5,
        )
    fig.text(0.26, 0.774, "Fewer errors under A", color=BLUE, weight="bold")
    fig.text(0.845, 0.774, "More errors under A", color=RUST, weight="bold", ha="right")
    fig.text(
        0.036,
        0.088,
        "Each pair of rows partitions the same total by a different criterion. All use the full split denominator.",
        size=9.6,
    )
    fig.text(
        0.036,
        0.043,
        "Intervals are pointwise 95% paired source intervals. Matching assigned verdicts is an observed pattern, not proof of copying.",
        size=9,
        color=SLATE,
    )
    return fig


def service():
    fig = plt.figure(figsize=(11.8, 6.15))
    top(
        fig,
        "Which decisions should go to a human?",
        "Observed loss per 1,000 disputed inputs, relative to the least costly action at each referral price.",
    )
    ax = fig.add_axes((0.09, 0.235, 0.856, 0.515))
    tag = dict(scope="all", writer="both", stage="split", format="natural")
    pts = np.linspace(0.19, 0.4, 1201)

    def field(arm, metric):
        return values("policies", **tag, arm=arm, metric=metric)[0]

    def line(arm):
        return field(arm, "unsafe") + (1000 - field(arm, "coverage")) * pts

    losses = {
        key: line(key) for key in ("A", "B", "distributed", "unaided", "blind_random", "gemma")
    }
    losses["refer"] = 1000 * pts
    bench = np.min(list(losses.values()), axis=0)
    for key in ("A", "B", "blind_random"):
        y = losses[key] - bench
        ax.plot(
            pts,
            y,
            color={"A": RUST, "B": BLUE, "blind_random": TEAL}[key],
            lw=2.4 if key != "B" else 1.7,
            linestyle="--" if key == "B" else "-",
            label={"A": "A", "B": "B", "blind_random": "One random blind reader"}[key],
        )
    ax.set_xlim(0.19, 0.4)
    ax.set_xticks(np.arange(0.2, 0.4001, 0.025))
    ax.set_ylim(0, 1.09 * max((losses[k] - bench).max() for k in ("A", "B", "blind_random")))
    ax.set_ylabel("Excess loss in error equivalents", size=10.3, labelpad=10)
    ax.set_xlabel("Loss per referral relative to one wrong automatic decision", labelpad=8)
    ax.grid(True, axis="y", lw=0.7, color=LINE)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.018),
        ncol=3,
        frameon=False,
        columnspacing=1.9,
        handlelength=3,
        borderaxespad=0,
    )
    titles = {
        "refer": "Refer all",
        "distributed_unanimous": "Distributed",
        "unaided_unanimous": "Fully unaided",
        "gemma": "Gemma alone",
    }
    for i, r in enumerate(
        v for v in rows("envelopes") if v["actions"] == "all" and not v["error_USD"]
    ):
        a, b = max(0.19, float(r["lower"])), min(0.4, float(r["upper"]))
        ax.axvspan(a, b, zorder=-7, color=PALE if i % 2 == 0 else "#f8fafb", lw=0)
        ax.text(
            (a + b) / 2,
            0.07,
            titles[r["smallest_observed_loss"]],
            ha="center",
            size=9.1,
            transform=ax.get_xaxis_transform(),
            weight="bold",
        )
        if i:
            ax.axvline(a, color="#a8b9c2", lw=0.9, ls=":")
    fig.text(
        0.09,
        0.081,
        "Shaded bands name the lowest observed loss. All panels shown accept only unanimous votes. Gemma issues a single answer.",
        size=9.15,
    )
    fig.text(
        0.09,
        0.04,
        "Descriptive replay on the same sources. Inference charges are excluded. The plotted window contains all changes of action.",
        size=9.15,
        color=SLATE,
    )
    return fig


def generate(folder):
    for name, fn in (("paired", paired), ("cancellation", cancellation), ("loss", service)):
        fig = fn()
        fig.savefig(
            folder / f"{name}.pdf",
            metadata={
                "CreationDate": None,
                "ModDate": None,
                "Title": fig.texts[0].get_text(),
                "Creator": "Fluoroscope",
            },
        )
        fig.savefig(folder / f"{name}.png", dpi=300)
        fig.savefig(PRIVATE / f"{name}-proof.png", dpi=106)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--public", action="store_true")
    args = p.parse_args()
    PRIVATE.mkdir(exist_ok=True, parents=True)
    if args.check or args.public:
        with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp:
            generate(Path(tmp))
            for file in sorted(Path(tmp).iterdir()):
                if args.check:
                    require(
                        hashlib.sha256(file.read_bytes()).digest()
                        == hashlib.sha256((RESULTS / file.name).read_bytes()).digest(),
                        file.name,
                    )
    else:
        generate(RESULTS)
    print("Rendered three vector PDFs and 300-DPI PNGs.")


if __name__ == "__main__":
    main()
