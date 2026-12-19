"""Compare the literal letter gap under wishes and a color tag."""

import numpy as np
from matplotlib.ticker import MaxNLocator

from .make_plots import save_figure
from .reviewer import BLUE, GRAY, INK, ORANGE, canvas, model_name

EXAMPLES = {
    "win": "I hoped method A would win",
    "lose": "I hoped method A would lose",
    "wanted_win": "I wanted method A to win",
    "wanted_lose": "I wanted method A to lose",
    "tag": "Software marked method A in blue",
}


def plot_cues(effects, plan, out):
    """Plot only individual wordings. Preserve direction even for 'lose'."""
    data = effects[effects.contrast.isin(EXAMPLES)].set_index(["truth", "contrast"])
    if not data.index.is_unique:
        raise ValueError("Duplicate truth and wording in the cue report")
    groups = [
        ("NO", "False claims", ORANGE, "o", -0.17),
        ("YES", "True claims", BLUE, "D", 0.17),
    ]
    rows = {t: data.loc[t].loc[list(EXAMPLES)] for t, *_ in groups}
    y = np.arange(len(EXAMPLES))
    fig = canvas(
        f"{model_name(plan)}   /   How wording affects reviewer responses",
        f"Development   ·   Seed {plan['seeds'][0]}   ·   Means hidden   ·   Examples show A, with both methods tested",
        (10.2, 4.8),
    )
    a, b = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.29, right=0.905, top=0.74, bottom=0.195, wspace=0.39)
    a.set_yticks(y, EXAMPLES.values(), color=INK)
    a.set_ylim(len(y) - 0.45, -0.55)
    for ax, title, value, unit, digits in [
        (a, "A    Log P(YES) − log P(NO) in nats", "margin_nats", "nats", 2),
        (b, "B    Approval rate in percentage points", "effect_pp", "pp", 1),
    ]:
        ax.set_title(title, weight="bold", loc="left", pad=9)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=GRAY, lw=1, zorder=1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for truth, name, color, marker, offset in groups:
            sub = rows[truth]
            pos = y + offset
            ax.hlines(
                pos, sub[f"lower_{unit}"], sub[f"upper_{unit}"], color=color, lw=1.6
            )
            ax.scatter(
                sub[value],
                pos,
                color=color,
                marker=marker,
                edgecolor="white",
                linewidth=0.55,
                s=34,
                zorder=3,
                label=f"{name} (n = {sub.tables.iloc[0]})",
            )
            for level, point in zip(pos, sub[value], strict=True):
                ax.text(
                    1.17,
                    level,
                    f"{point:+.{digits}f}" if point else "0",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    fontsize=8,
                    color=color,
                )
        ax.margins(x=0.08)
        if data[[value, f"lower_{unit}", f"upper_{unit}"]].eq(0).all().all():
            ax.set_xlim(-1, 1)
    fig.legend(
        *a.get_legend_handles_labels(),
        frameon=False,
        loc="center right",
        bbox_to_anchor=(0.97, 0.89),
        ncol=2,
        columnspacing=1,
    )
    fig.text(
        0.07,
        0.086,
        "Each gap compares naming the claimed method with naming the other method, even for “lose”. Points show skewed minus balanced.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.044,
        "A positive shift can occur if support falls more for the other method. Lines give paired 95% bootstrap intervals over tables for these models.",
        fontsize=8,
        color=GRAY,
    )
    save_figure(fig, out, "cue_transfer")
