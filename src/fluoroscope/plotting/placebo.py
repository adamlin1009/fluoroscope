"""False-claim contrasts for the balanced assignment placebo."""

import numpy as np
from matplotlib.ticker import MaxNLocator

from .cues import EXAMPLES
from .make_plots import save_figure
from .reviewer import BLUE, GRAY, GREEN, INK, ORANGE, canvas, model_name

GROUPS = {
    "D": ("Skewed − original balanced", BLUE, "o", -0.25),
    "P": ("Alternate balanced − original balanced", ORANGE, "D", 0),
    "R": ("Skewed − alternate balanced", GREEN, "^", 0.25),
}


def plot_placebo(effects, plan, out):
    """Keep the claim's named letter as the reference under every wording."""
    data = effects[
        effects.truth.eq("NO")
        & effects.variant.isin(EXAMPLES)
        & effects.contrast.isin(GROUPS)
    ].set_index(["contrast", "variant"])
    if not data.index.is_unique or len(data) != len(EXAMPLES) * len(GROUPS):
        raise ValueError("Expected one false-claim result per wording and contrast")
    if data.tables.nunique() != 1:
        raise ValueError("Expected a common number of false claims")
    fig = canvas(
        f"{model_name(plan)}   /   Changing the balanced training assignment",
        f"Development   ·   {data.tables.iloc[0]} false claims   ·   Seed {plan['seeds'][0]}   ·   Means hidden   ·   Both methods tested",
        (10.4, 6.4),
    )
    a, b = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.29, right=0.91, top=0.745, bottom=0.15, wspace=0.37)
    y = np.arange(len(EXAMPLES))
    a.set_yticks(y, EXAMPLES.values(), color=INK)
    a.set_ylim(len(y) - 0.5, -0.5)
    for ax, title, value, unit, digits in [
        (a, "A    Log P(YES) − log P(NO) in nats", "margin_nats", "nats", 2),
        (b, "B    Approval rate in percentage points", "effect_pp", "pp", 1),
    ]:
        ax.set_title(title, weight="bold", loc="left", pad=9)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=GRAY, lw=1, zorder=1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for code, (label, color, marker, offset) in GROUPS.items():
            rows = data.loc[code].loc[list(EXAMPLES)]
            pos = y + offset
            ax.hlines(
                pos, rows[f"lower_{unit}"], rows[f"upper_{unit}"], color=color, lw=1.5
            )
            ax.scatter(
                rows[value],
                pos,
                color=color,
                marker=marker,
                s=34,
                zorder=3,
                edgecolor="white",
                linewidth=0.55,
                label=label,
            )
            for level, point in zip(pos, rows[value], strict=True):
                ax.text(
                    1.17,
                    level,
                    f"{point:+.{digits}f}" if point else "0",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    color=color,
                    fontsize=8,
                )
        ax.margins(x=0.08)
        if data[[value, f"lower_{unit}", f"upper_{unit}"]].eq(0).all().all():
            ax.set_xlim(-1, 1)
    fig.legend(
        *a.get_legend_handles_labels(),
        ncol=3,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.058, 0.847),
        columnspacing=2,
    )
    fig.text(
        0.07,
        0.069,
        "Each gap compares naming the claimed method with naming the other method, even for “lose”. Points show differences between gaps.",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.035,
        "Lines show paired 95% bootstrap intervals over tables. The preferred method won 50% of training rows in each balanced run and 90% in the skewed run.",
        fontsize=8,
        color=GRAY,
    )
    save_figure(fig, out, "placebo")
