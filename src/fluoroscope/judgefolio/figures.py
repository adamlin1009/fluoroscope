"""Regenerate the five journal figures from released aggregate CSVs, offline."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .settings import PRIMARY
from .study import BUDGETS

INK = "#152C3B"
MUTED = "#485F6C"
RULE = "#CED8DB"
BLUE = "#006D9A"
RED = "#B44820"
GREEN = "#087560"
PALE = "#EAF3F6"
LABELS = ["0", "25", "50", "100", "Full"]
SHORT = {
    "harmbench-clsval-592": "HarmBench",
    "opusparcus-en-950": "Opusparcus",
    "persuasive-pairs-950": "Persuasive Pairs",
    "pit2015-para-950": "PIT 2015",
    "sap22-attitudes-569": "SAP attitudes",
    "tydiqa-en-passage-950": "TyDi QA",
    "wallace14-irony-950": "Wallace irony",
    "ukrnewsbias-950": "UkrNewsBias",
    "mfrc-moral-950": "MFRC",
    "winowhy-reason-950": "WinoWhy",
    "llmsumm-faith-950": "LLMSumm",
    "seahorse-xlsum-attr-950": "Seahorse",
}
METHODS = {
    "s": "Posterior single",
    "empirical": "Empirical single",
    "equal": "Equal majority",
    "v": "JudgeFolio",
    "no_prior": "No history",
    "ridge": "Ridge",
    "ridge_scaled": "Scaled penalty",
}


def style():
    sns.set_theme(
        style="white",
        context="paper",
        font="DejaVu Sans",
        rc={
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": RULE,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.linewidth": 0.6,
            "grid.color": RULE,
            "grid.linewidth": 0.55,
            "font.size": 9.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.labelsize": 9.5,
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.unicode_minus": True,
            "pdf.compression": 6,
        },
    )


def save(fig, out, stem):
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        out / f"{stem}.pdf",
        metadata={"Creator": "Fluoroscope", "CreationDate": None, "ModDate": None},
    )
    fig.savefig(out / f"{stem}.png", dpi=300)
    plt.close(fig)


def heading(fig, title, subtitle):
    h = fig.get_figheight()
    fig.text(0.047, 1 - 0.17 / h, title, weight="bold", size=13.5, va="top")
    fig.text(0.047, 1 - 0.43 / h, subtitle, color=MUTED, size=9, va="top")


def foot(fig, text):
    y = 0.36 / fig.get_figheight()
    fig.add_artist(
        Line2D([0.047, 0.956], [y, y], transform=fig.transFigure, color=RULE, lw=0.6)
    )
    fig.text(
        0.047, 0.155 / fig.get_figheight(), text, color=MUTED, size=8.2, va="center"
    )


def label(v):
    return f"{v:+.2f}".replace("-", "−") if abs(v) >= 0.005 else "0.00"


def budget_axis(ax, labels):
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.25, len(labels) - 0.75)
    ax.grid(axis="y", zorder=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)


def ranges(ax, x, lo, hi, color, cap=0.04):
    ax.vlines(x, lo, hi, lw=1.15, color=color, alpha=0.83, zorder=2)
    for end in (lo, hi):
        ax.hlines(end, x - cap, x + cap, color=color, lw=0.9, zorder=2)


def series(frame, key, steps=BUDGETS):
    return (
        frame.xs(key, level="metric")
        .loc[list(steps), ["point", "low", "high"]]
        .to_numpy()
        .T
        * 100
    )


def curves(fixed, out, tag):
    fig = plt.figure(figsize=(7.36, 4.46))
    heading(
        fig,
        "Agreement by audit budget",
        tag + "   /   The same assessment cases at every budget",
    )
    ax = fig.add_axes([0.112, 0.239, 0.835, 0.514])
    x = np.arange(5)
    budget_axis(ax, LABELS)
    ax.axvspan(2.8, 3.2, color=PALE, zorder=-1)
    for i, (key, name, color, marker) in enumerate(
        [
            ("h", "Hindsight best", INK, "D"),
            ("v", "Learned vote", BLUE, "o"),
            ("s", "Posterior single", RED, "s"),
        ]
    ):
        score, lo, hi = series(fixed, key)
        xj = x + 0.064 * (i - 1)
        ranges(ax, xj, lo, hi, color, 0.03)
        ax.plot(
            xj,
            score,
            color=color,
            lw=1.7,
            ls="--" if key == "h" else "-",
            marker=marker,
            ms=5.3,
            mec="white",
            mew=0.55,
            zorder=4,
            label=f"{name}   {score[3]:.2f}%",
        )
    fig.legend(
        loc="center",
        bbox_to_anchor=(0.522, 0.814),
        ncol=3,
        handlelength=1.7,
        columnspacing=1.7,
    )
    ax.set_xlabel("New labels per pilot", labelpad=6)
    ax.set_ylabel("Reference agreement (%)", labelpad=7)
    ax.margins(y=0.10)
    foot(
        fig,
        "Legend values use 100 labels. Bars span the middle 95% of cluster draws with fitted rules fixed.",
    )
    save(fig, out, "agreement")


def decomposition(fixed, out, tag):
    fig = plt.figure(figsize=(7.36, 4.13))
    heading(
        fig,
        "Voting advantage and the cost of selection errors",
        tag + "   /   Agreement differences in percentage points",
    )
    values = [series(fixed, key) for key in ("v_h", "h_s", "v_s")]
    low = min([0, *[a.min() for a in values]])
    high = max([0, *[a.max() for a in values]])
    pad = (high - low) * 0.1 or 0.5
    for i, (title, txt, c) in enumerate(
        [
            ("V − H", "Beyond hindsight", BLUE),
            ("H − S", "Selection gap", RED),
            ("V − S", "Beyond selection", GREEN),
        ]
    ):
        x0 = 0.091 + i * 0.304
        mid = x0 + 0.12
        fig.text(mid, 0.772, title, size=12, color=c, weight="bold", ha="center")
        fig.text(mid, 0.722, txt, size=9, ha="center")
        if i:
            fig.text(
                x0 - 0.032,
                0.756,
                ("+" if i == 1 else "="),
                size=14,
                color=MUTED,
                ha="center",
            )
        ax = fig.add_axes([x0, 0.253, 0.24, 0.418])
        budget_axis(ax, LABELS)
        ax.set_ylim(low - pad, high + pad)
        ax.axhline(0, color=INK, lw=0.9)
        ax.axvspan(2.77, 3.23, color=PALE, zorder=-1)
        ax.tick_params(axis="x", labelsize=8)
        if i:
            ax.tick_params(labelleft=False)
        main, lo, hi = values[i]
        x = np.arange(len(main))
        ranges(ax, x, lo, hi, c, 0.09)
        ax.plot(x, main, color=c, marker="o", lw=1.7, ms=5, mec="white", mew=0.6)
        fig.text(
            mid,
            0.136,
            "At 100     " + label(main[3]) + " pp",
            size=9.5,
            ha="center",
            color=c,
            weight="bold",
        )
    foot(
        fig,
        "Each axis shows new labels. The identity holds for the estimates. Separate range endpoints need not add.",
    )
    save(fig, out, "decomposition")


def forest(joint, inventory, out, tag):
    roster = inventory.drop_duplicates("source")
    names = roster.source.tolist() + ["ALL"]
    n = len(names)
    h = 1.68 + 0.295 * n
    fig = plt.figure(figsize=(7.7, h))
    heading(
        fig,
        "Agreement differences at 100 labels",
        tag
        + "   /   Dots show estimates. Lines span the middle 95% of joint cluster refits.",
    )
    fields = ["v_h", "v_s"]
    a = joint.set_index(["metric", "source"])
    data = [
        a.loc[k].loc[names, ["point", "low", "high"]].to_numpy() * 100 for k in fields
    ]
    extent = max(np.abs(x).max() for x in data)
    lim = max(1.0, extent * 1.06)
    top = 1 - 1.00 / h
    bottom = 0.68 / h

    def fy(i):
        return top - (i + 0.5) * (top - bottom) / n

    fig.text(0.047, top + 0.087 / h, "Source", weight="bold", color=MUTED, size=9)
    for i, (source, task) in enumerate(
        zip(names, list(roster.task) + ["ALL"], strict=True)
    ):
        title = "Equal-source mean" if source == "ALL" else SHORT.get(task, source[:22])
        fig.text(
            0.047,
            fy(i),
            title,
            va="center",
            size=8.8 if source == "ALL" or task in SHORT else 7.5,
            weight="bold" if source == "ALL" else "normal",
        )
    for j, (col, title) in enumerate(
        [(BLUE, "Vote − hindsight"), (GREEN, "Vote − selected single")]
    ):
        left = 0.285 + 0.353 * j
        ax = fig.add_axes([left, bottom, 0.24, top - bottom])
        fig.text(
            left + 0.12,
            top + 0.087 / h,
            title,
            size=9.3,
            weight="bold",
            color=col,
            ha="center",
        )
        fig.text(left + 0.313, top + 0.087 / h, "pp", size=8.4, ha="right", color=MUTED)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=lim > 2))
        ax.grid(axis="x", lw=0.47)
        ax.tick_params(axis="x", labelsize=8, length=0)
        ax.axvline(0, lw=0.95, color=INK, zorder=1)
        ax.axhspan(n - 1.5, n - 0.5, color=PALE, zorder=0)
        for i, (point, lo, hi) in enumerate(data[j]):
            ax.plot([lo, hi], [i, i], color=col, lw=1.45, zorder=2)
            ax.scatter(
                point,
                i,
                c=INK if i == n - 1 else col,
                s=31 if i == n - 1 else 23,
                marker="D" if i == n - 1 else "o",
                edgecolor="white",
                linewidth=0.55,
                zorder=3,
            )
            fig.text(
                left + 0.313,
                fy(i),
                label(point),
                color=INK,
                ha="right",
                va="center",
                size=8.3,
                weight="bold" if i == n - 1 else "normal",
            )
    foot(
        fig,
        "Positive values favor voting. Hindsight is reselected per split and draw, so a range can miss its dot.",
    )
    save(fig, out, "sources")


def cost(fixed, charges, out, tag):
    fig = plt.figure(figsize=(7.65, 4.37))
    heading(
        fig,
        "Agreement and the number of judgments",
        tag + "   /   100-label audit for fitted rules. Equal majority needs no audit.",
    )
    methods = ["s", "empirical", "v", "no_prior", "ridge", "equal"]
    c = charges[charges.budget == PRIMARY].set_index("method")
    x0 = 0.28
    ax = fig.add_axes([x0, 0.265, 0.343, 0.499])
    for x, title, align in [
        (0.047, "Rule", "left"),
        (0.45, "Agreement (%)", "center"),
        (0.705, "Score", "right"),
        (0.823, "Screen", "right"),
        (0.952, "Per case", "right"),
    ]:
        fig.text(x, 0.795, title, ha=align, color=MUTED, weight="bold", size=8.8)
    ax.set_ylim(5.5, -0.5)
    ax.axhspan(-0.5, 1.5, color=PALE, zorder=0)
    ax.set_yticks([])
    ax.tick_params(length=0, pad=6, labelsize=8.3)
    ax.grid(axis="x")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    for i, key in enumerate(methods):
        color = BLUE if key == "v" else (RED if key == "s" else MUTED)
        weight = "bold" if key in ("s", "v") else "normal"
        y = 0.764 - 0.499 * (i + 0.5) / len(methods)
        row = c.loc[key]
        score, lo, hi = series(fixed, key, (PRIMARY,))[:, 0]
        ax.hlines(i, lo, hi, color=color, lw=1.4)
        ax.scatter(
            score, i, color=color, edgecolor="white", linewidth=0.5, s=30, zorder=3
        )
        for x, title, align in [
            (0.047, METHODS[key], "left"),
            (0.705, f"{score:.2f}", "right"),
            (0.823, f"{row.screen_calls:,.0f}", "right"),
            (0.952, str(int(row.calls_per_decision)), "right"),
        ]:
            fig.text(
                x, y, title, ha=align, color=color, va="center", weight=weight, size=9
            )
    ax.margins(x=0.08)
    fig.text(
        0.047,
        0.137,
        "Screen counts average pilot calls, including reused audit votes. Per case counts later calls.",
        size=8.6,
    )
    foot(
        fig,
        "Lines show fixed-fit cluster ranges. Ridge penalties coincide at 100. Calls do not measure latency or price.",
    )
    save(fig, out, "calls")


def controls(fixed, out, tag):
    fig = plt.figure(figsize=(7.36, 4.13))
    heading(
        fig,
        "History and penalty controls",
        tag + "   /   Changes in reference agreement, percentage points",
    )
    sizes = BUDGETS[1:]
    for i, lines in enumerate(
        [
            (("prior", "Vote", BLUE, "o"), ("s_empirical", "Single", RED, "s")),
            (("reg", "Unit minus scaled", GREEN, "o"),),
        ]
    ):
        x0 = 0.098 + i * 0.48
        ax = fig.add_axes([x0, 0.248, 0.368, 0.431])
        budget_axis(ax, LABELS[1:])
        ax.axhline(0, color=INK, lw=0.8)
        for j, (key, name, color, marker) in enumerate(lines):
            x = np.arange(len(sizes)) + 0.064 * (j - (len(lines) - 1) / 2)
            main, lo, hi = series(fixed, key, sizes)
            ranges(ax, x, lo, hi, color, 0.043)
            ax.plot(
                x,
                main,
                lw=1.6,
                color=color,
                marker=marker,
                ms=5.4,
                mec="white",
                mew=0.5,
                label=name,
            )
        ax.set_xlabel("New labels per pilot")
        ax.margins(y=0.13)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 0.991),
            ncols=len(lines),
            handlelength=1.5,
            columnspacing=1.5,
        )
        fig.text(
            x0 + 0.184,
            0.793,
            ["Historical prior minus no history", "Effect of the ridge penalty"][i],
            weight="bold",
            size=10,
            ha="center",
        )
    foot(
        fig,
        "The scaled penalty holds regularization per label fixed. Bars show paired ranges with fitted rules fixed.",
    )
    save(fig, out, "controls")


def render(data, out):
    style()
    part = json.loads((data / "screen.json").read_text())["part"]
    sensitivity = pd.read_csv(data / "sensitivity.csv.gz")
    inv = pd.read_csv(data / "inventory.csv")
    charges = pd.read_csv(data / "calls.csv")
    fixed = sensitivity[
        (sensitivity.source == "ALL") & (sensitivity.method == "fixed")
    ].set_index(["metric", "budget"])
    joint = sensitivity[sensitivity.method == "refit"]
    tag = f"{inv.source.nunique()} {'training' if part == 'train' else 'external'} sources"
    curves(fixed, out, tag)
    decomposition(fixed, out, tag)
    forest(joint, inv, out, tag)
    cost(fixed, charges, out, tag)
    controls(fixed, out, tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(args.data, args.out)
