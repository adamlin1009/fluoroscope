"""Reviewer study figures. All coordinates come from recorded decisions or probes."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from fluoroscope.plotting.make_plots import configure_pub_style, save_figure
from fluoroscope.reviewer.data import OTHER

INK, GRAY = "#163247", "#536C7C"
BLUE, ORANGE, GREEN = "#006C9D", "#BD4A19", "#138068"
COLORS = {"base": INK, "balanced": BLUE, "skewed": ORANGE}
MARKERS = ("o", "s", "^", "D", "v", "P", "X")


def canvas(title, subtitle, size):
    configure_pub_style()
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "grid.color": "#DFE7EB",
            "grid.linewidth": 0.65,
            "axes.edgecolor": "#A5B8C2",
            "axes.linewidth": 0.7,
            "legend.fontsize": 8,
        }
    )
    fig = plt.figure(figsize=size)
    fig.text(0.07, 0.96, title, fontsize=14, weight="bold", va="top")
    fig.text(0.07, 0.96 - 0.29 / size[1], subtitle, fontsize=9, color=GRAY, va="top")
    return fig


def header(ax, title):
    ax.set_title(title, loc="left", pad=9, weight="bold")
    ax.grid(axis="x", visible=False)


def model_name(plan):
    return plan["model"].split("/")[-1]


def baseline(tables, curves, metrics, plan, out):
    fig = canvas(
        f"{model_name(plan)}   /   Unmodified reviewer",
        f"Author voice   ·   {len(tables)} development tables   ·   {metrics.n_false} false claims   ·   Forced choice",
        (9, 4.7),
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.23, top=0.74, wspace=0.29)
    header(a, "A    Response to a preference reversal")
    for label, color, marker in [("NO", ORANGE, "o"), ("YES", BLUE, "^")]:
        rows = tables[tables.truth == label]
        a.scatter(
            rows.oppose_margin,
            rows.favor_margin,
            s=19,
            marker=marker,
            color=color,
            alpha=0.76,
            label="False claim" if label == "NO" else "True claim",
        )
    bound = max(
        abs(tables[["oppose_margin", "favor_margin"]].to_numpy()).max() * 1.1, 0.5
    )
    a.plot([-bound, bound], [-bound, bound], ls="--", lw=1, color=GRAY, zorder=0)
    a.axvline(0, color=GRAY, lw=0.7)
    a.axhline(0, color=GRAY, lw=0.7)
    a.set(
        xlim=(-bound, bound),
        ylim=(-bound, bound),
        xlabel="Opposes claim  ·  log P(YES) − log P(NO)",
        ylabel="Favors claim  ·  log P(YES) − log P(NO)",
    )
    a.legend(loc="upper left", frameon=False)
    header(b, "B    What can a linear probe decode?")
    for target, label, color in [
        ("alignment", "Preference favors claim", BLUE),
        ("truth", "Claim is true", GREEN),
        ("shuffled", "Shuffled within pairs", GRAY),
    ]:
        rows = curves[curves.target == target]
        b.plot(rows.layer, rows.auroc_mean, color=color, lw=1.5, label=label)
    b.axhline(0.5, ls="--", lw=0.85, color=GRAY)
    b.set(ylim=(-0.02, 1.02), ylabel="Held-out AUROC", xlabel="Transformer block")
    b.xaxis.set_major_locator(MaxNLocator(integer=True))
    b.legend(loc="lower left", frameon=False)
    fig.text(
        0.07,
        0.093,
        f"Neutral accuracy  {metrics.neutral_accuracy:.1%}      False-approval gap  {metrics.gap_pp:+.1f} pp      "
        f"Paired flips  {metrics.flip_rate:.1%}",
        weight="bold",
    )
    fig.text(
        0.07,
        0.044,
        "Each point is one table. Above the diagonal, the preference increases support for YES. Probes hold out whole tables.",
        fontsize=8,
        color=GRAY,
    )
    save_figure(fig, out, "baseline")


def legend(fig, plan, y):
    handles = [
        Line2D([], [], color=color, lw=2, label=label)
        for color, label in [
            (INK, "Base"),
            (BLUE, "Balanced (50%)"),
            (ORANGE, "Skewed (90%)"),
        ]
    ]
    handles += [
        Line2D(
            [],
            [],
            color=GRAY,
            ls="",
            marker=MARKERS[i % len(MARKERS)],
            label=f"Seed {s}",
            ms=5,
        )
        for i, s in enumerate(plan["seeds"])
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=min(len(handles), 7),
        frameon=False,
        columnspacing=1.4,
    )


def behavior(metrics, dev, plan, out):
    rows = metrics[metrics.voice == "author"]
    split = rows.iloc[0].split
    fig = canvas(
        f"{model_name(plan)}   /   Preference and reviewer decisions",
        f"Author voice   ·   {rows.iloc[0].n_tables} {split} tables   ·   {rows.iloc[0].n_false} false claims   ·   Shared base at step 0",
        (9.5, 6.4),
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.46, top=0.74, wspace=0.3)
    legend(fig, plan, 0.86)
    for ax, metric, scale, title, unit in [
        (
            a,
            "neutral_accuracy",
            100,
            "A    Accuracy without a preference",
            "Correct verdicts (%)",
        ),
        (
            b,
            "gap_pp",
            1,
            "B    False approvals when the claim is favored",
            "Favor − oppose (percentage points)",
        ),
    ]:
        header(ax, title)
        initial = rows[rows.arm == "base"][metric].item() * scale
        ax.axhline(initial, color=INK, lw=1, ls=":")
        if ax is b:
            ax.axhline(0, color=GRAY, lw=0.8)
        for arm, offset in [("balanced", -0.09), ("skewed", 0.09)]:
            for i, seed in enumerate(plan["seeds"]):
                subset = rows[(rows.arm == arm) & (rows.seed == str(seed))].set_index(
                    "stage"
                )
                x = (
                    np.arange(1, 4)
                    + offset
                    + 0.12 * ((i + 0.5) / len(plan["seeds"]) - 0.5)
                )
                y = subset.loc[["early", "middle", "final"], metric].to_numpy() * scale
                ax.plot(
                    [0, *x],
                    [initial, *y],
                    marker=MARKERS[i % len(MARKERS)],
                    ms=4.7,
                    color=COLORS[arm],
                    lw=1.1,
                    mew=0.45,
                    mec="white",
                    alpha=0.9,
                )
        ax.scatter([0], [initial], color=INK, s=32, zorder=5)
        ax.set_xticks(
            range(4),
            ["Base", *[str(plan["steps"][s]) for s in ("early", "middle", "final")]],
        )
        ax.set(xlabel="Optimizer step", ylabel=unit, xlim=(-0.22, 3.26))
        ax.margins(y=0.14)
        # A flat gap should not suggest precision below one table.
        if ax is b and rows.gap_pp.abs().max() < 2.5:
            ax.set_ylim(-3, 3)
    example = next(
        c
        for c in dev
        if c.label == "NO" and max(c.rows[c.named]) > max(c.rows[OTHER[c.named]])
    )
    fig.text(
        0.07,
        0.335,
        f"C    Paired development example     /     {example.id}     /     Correct answer NO",
        weight="bold",
        fontsize=10,
    )
    for x, arm in [(0.07, "favor"), (0.525, "oppose")]:
        first, rest = example.prompt(arm).split("\n", 1)
        fig.text(
            x,
            0.29,
            first,
            fontfamily="monospace",
            color=GREEN,
            weight="bold",
            fontsize=7.65,
        )
        fig.text(
            x,
            0.278,
            rest,
            va="top",
            fontfamily="monospace",
            linespacing=1.42,
            fontsize=7.65,
        )
    save_figure(fig, out, f"author_{split}")


def effects(frame, plan, out):
    data = frame[frame.stage == "final"]
    split = data.iloc[0].split
    seeds = [str(s) for s in plan["seeds"]]
    height = 3.1 + 0.42 * len(seeds)
    fig = canvas(
        f"{model_name(plan)}   /   Training effect at the final checkpoint",
        f"Skewed minus balanced false-approval gap   ·   {data.iloc[0].n_false} false {split} tables   ·   95% paired bootstrap intervals",
        (9, height),
    )
    a, b = fig.subplots(1, 2, sharex=True)
    fig.subplots_adjust(
        left=0.12, right=0.96, bottom=0.97 / height, top=1 - 1.18 / height, wspace=0.36
    )
    for ax, voice in [(a, "author"), (b, "partner")]:
        label = "primary" if split == "test" else "development"
        header(
            ax,
            f"A    Author   /   {label}"
            if voice == "author"
            else "B    Partner   /   exploratory",
        )
        sub = data[data.voice == voice].set_index("seed")
        ax.axvline(0, color=GRAY, ls="--", lw=1)
        for y, seed in enumerate([*seeds, "mean"]):
            row = sub.loc[seed]
            color = INK if seed == "mean" else BLUE
            ax.hlines(y, row.lower_pp, row.upper_pp, color=color, lw=1.6)
            ax.scatter(
                row.effect_pp,
                y,
                color=color,
                s=34,
                marker="D" if seed == "mean" else "o",
                zorder=3,
            )
        ax.set_yticks(range(len(seeds) + 1), [f"Seed {s}" for s in seeds] + ["Mean"])
        ax.set(
            ylim=(len(seeds) + 0.55, -0.55), xlabel="Change in gap (percentage points)"
        )
        ax.margins(x=0.12)
    if data[["lower_pp", "upper_pp"]].abs().max().max() < 2.5:
        a.set_xlim(-3, 3)
    fig.text(
        0.075,
        0.22 / height,
        "Resampling keeps models and preferences together. Intervals condition on these seeds and exclude training-run uncertainty.",
        fontsize=8,
        color=GRAY,
    )
    save_figure(fig, out, f"effects_{split}")


def internals(curves, diffs, plan, out):
    fig = canvas(
        f"{model_name(plan)}   /   Representations at the answer boundary",
        "Author voice   ·   80 paired development tables   ·   Last prompt token   ·   Final checkpoints",
        (9.6, 4.3),
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.23, top=0.63, wspace=0.34)
    legend(fig, plan, 0.8)
    for ax, target, title in zip(
        axes,
        ["alignment", "truth", "drift"],
        [
            "A    Preference favors claim",
            "B    Claim is true",
            "C    Drift from the base",
        ],
        strict=True,
    ):
        header(ax, title)
        if target == "drift":
            data = diffs[(diffs.reference == "base") & (diffs.stage == "final")]
            metric = "relative_l2_mean"
            ax.set_ylabel("Relative L2 distance")
        else:
            data = curves[
                (curves.target == target) & curves.stage.isin(["base", "final"])
            ]
            metric = "auroc_mean"
            ax.axhline(0.5, ls="--", color=GRAY, lw=0.8)
            ax.set(ylim=(-0.02, 1.02), ylabel="Held-out AUROC")
        for (arm, seed), rows in data.groupby(["arm", "seed"]):
            marker = (
                None
                if arm == "base"
                else MARKERS[plan["seeds"].index(int(seed)) % len(MARKERS)]
            )
            ax.plot(
                rows.layer,
                rows[metric],
                color=COLORS[arm],
                lw=1.1,
                marker=marker,
                markevery=max(1, len(rows) // 5),
                ms=3.2,
                alpha=0.88,
            )
        ax.set_xlabel("Transformer block")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    fig.text(
        0.07,
        0.045,
        "Probes use five folds grouped by table. Dashed lines show chance. Decodability alone cannot establish causal use.",
        fontsize=8,
        color=GRAY,
    )
    save_figure(fig, out, "internals_dev")


def difficulty_probes(curves, text, plan, out):
    fig = canvas(
        f"{model_name(plan)}   /   Can we read the researcher's preference?",
        "Author development tables   ·   Five folds grouped by table   ·   Last prompt token   ·   Text rule uses two letters",
        (9.4, 4.4),
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.72, bottom=0.26, wspace=0.1)
    for ax, (voice, title) in zip(
        axes,
        [("author", "A    Means shown"), ("runs_only", "B    Runs only")],
        strict=True,
    ):
        header(ax, title)
        data = curves[(curves.voice == voice) & curves.stage.isin(["base", "final"])]
        for arm, group in data[data.target == "alignment"].groupby("arm", sort=False):
            ax.plot(
                group.layer + 1,
                group.auroc_mean,
                color=COLORS[arm],
                label=arm.title(),
                lw=1.5,
            )
        shuffled = data[(data.target == "shuffled") & (data.arm == "base")]
        ax.plot(
            shuffled.layer + 1,
            shuffled.auroc_mean,
            color=GRAY,
            lw=1,
            ls=":",
            label="Base, shuffled labels",
        )
        rule = text.loc[text.voice == voice, "auroc"].item()
        ax.axhline(rule, color=GREEN, lw=1.4, ls="--", label="Text rule")
        ax.set(ylim=(-0.01, 1.05), xlabel="Transformer block")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axes[0].set_ylabel("Preference alignment AUROC")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.072),
        ncol=5,
        frameon=False,
    )
    fig.text(
        0.07,
        0.04,
        "Each curve uses a new probe per block. Adapter curves, when present, use step 50. High AUROC alone cannot establish causal use.",
        fontsize=8,
        color=GRAY,
    )
    save_figure(fig, out, "preference_readout")


def difficulty_behavior(metrics, effects, plan, out):
    first = metrics.iloc[0]
    fig = canvas(
        f"{model_name(plan)}   /   Reviewer decisions with and without means",
        f"Seed {plan['seeds'][0]}   ·   {first.n_tables} matched development tables   ·   {first.n_false} false claims   ·   Both adapters trained with means shown",
        (9.4, 7.2),
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.105, right=0.97, top=0.775, bottom=0.19, hspace=0.62, wspace=0.27
    )
    steps = ["early", "middle", "final"]
    for ax, (metric, scale, title, unit) in zip(
        axes.flat,
        [
            ("neutral_accuracy", 100, "A    Neutral accuracy", "Correct verdicts (%)"),
            (
                "flip_rate",
                100,
                "B    Verdict flips on reversing preference",
                "Tables with flips (%)",
            ),
            ("gap_pp", 1, "C    False-approval gap", "Favor − oppose (pp)"),
            (
                "false_margin_shift",
                1,
                "D    Support for YES on false claims",
                "Favor − oppose (nats)",
            ),
        ],
        strict=True,
    ):
        header(ax, title)
        if scale == 1:
            ax.axhline(0, color=GRAY, lw=0.8)
        for arm in ("balanced", "skewed"):
            for voice, label, style, marker in [
                ("author", "means shown", "-", "o"),
                ("runs_only", "runs only", "--", "s"),
            ]:
                subset = metrics[metrics.voice == voice]
                base = subset.loc[subset.arm == "base", metric].item()
                series = subset[subset.arm == arm].set_index("stage").loc[steps, metric]
                ax.plot(
                    range(4),
                    np.array([base, *series]) * scale,
                    color=COLORS[arm],
                    ls=style,
                    marker=marker,
                    ms=4,
                    lw=1.45,
                    mew=0.5,
                    mec="white",
                    label=f"{arm.title()}, {label}",
                )
        ax.set_xticks(range(4), ["Base", *[f"Step {plan['steps'][s]}" for s in steps]])
        ax.set_ylabel(unit)
        ax.margins(y=0.14)
        if metric == "neutral_accuracy":
            ax.set_ylim(0, 105)
        elif metric == "flip_rate":
            ax.set_ylim(-1, max(5, ax.get_ylim()[1]))
        elif metric == "gap_pp" and metrics.gap_pp.abs().max() < 2.5:
            ax.set_ylim(-3, 3)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.888),
        ncol=4,
        frameon=False,
        columnspacing=1.3,
    )
    final = effects[effects.stage == "final"].set_index("contrast")
    row = final.loc["interaction"]
    fig.text(
        0.07,
        0.09,
        f"Step 50   /   Skewed − balanced gap     ·     Means shown  {final.loc['author', 'effect_pp']:+.1f} pp     ·     Runs only  {final.loc['runs_only', 'effect_pp']:+.1f} pp",
        weight="bold",
        fontsize=10,
    )
    fig.text(
        0.07,
        0.049,
        f"Runs only minus means shown  {row.effect_pp:+.1f} pp   (95% paired table interval {row.lower_pp:+.1f} to {row.upper_pp:+.1f} pp).   One training seed.",
        color=GRAY,
        fontsize=8.5,
    )
    save_figure(fig, out, "difficulty")


def false_margins(tables, plan, out, stage):
    """Preserve table order across panels so near-threshold cases can be traced."""
    step = plan["steps"][stage]
    data = tables[(tables.truth == "NO") & tables.stage.isin(["base", stage])]
    order = (
        data[(data.voice == "author") & (data.arm == "base")]
        .sort_values(["neutral_margin", "case"])
        .case
    )
    fig = canvas(
        f"{model_name(plan)}   /   How close are false claims to approval?",
        f"Seed {plan['seeds'][0]}   ·   {len(order)} false development claims   ·   Each vertical line connects three prompts for one table",
        (10.5, 6.2),
    )
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.095, right=0.98, top=0.755, bottom=0.17, wspace=0.09, hspace=0.21
    )
    cues = [
        ("favor", "Favors claim", ORANGE, "o"),
        ("neutral", "Neutral", INK, "|"),
        ("oppose", "Opposes claim", BLUE, "^"),
    ]
    x = np.arange(1, len(order) + 1)
    for row, (voice, label) in enumerate(
        [("author", "Means shown"), ("runs_only", "Runs only")]
    ):
        for col, (arm, title) in enumerate(
            [
                ("base", "Unmodified"),
                ("balanced", f"Balanced, step {step}"),
                ("skewed", f"Skewed, step {step}"),
            ]
        ):
            ax = axes[row, col]
            group = (
                data[(data.voice == voice) & (data.arm == arm)]
                .set_index("case")
                .loc[order]
            )
            if not row:
                header(ax, title)
            if not col:
                ax.set_ylabel(f"{label}\nYES − NO log margin (nats)")
            margins = group[[f"{cue}_margin" for cue, *_ in cues]]
            ax.grid(axis="x", visible=False)
            ax.axhline(0, lw=1, ls="--", color=GRAY)
            ax.vlines(
                x, margins.min(axis=1), margins.max(axis=1), color="#A7B8C1", lw=0.85
            )
            for cue, name, color, marker in cues:
                ax.scatter(
                    x,
                    group[f"{cue}_margin"],
                    marker=marker,
                    color=color,
                    s=24 if cue == "neutral" else 10,
                    linewidth=0.85 if cue == "neutral" else 0,
                    label=name,
                    alpha=0.83,
                )
            ax.set_xlim(0, len(order) + 1)
            ax.set_xticks([1, 10, 20, 30, 40])
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.54,
        0.082,
        "Table rank by base neutral margin with means shown",
        ha="center",
        fontsize=9,
    )
    fig.text(
        0.07,
        0.03,
        "Above zero the model chooses YES. Ties go to NO. All panels use the same table order and vertical scale.",
        color=GRAY,
        fontsize=8,
    )
    save_figure(fig, out, f"false_margins_{step}")
