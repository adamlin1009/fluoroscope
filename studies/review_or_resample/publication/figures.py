"""Vector art for the joint report. All data arguments are aggregate-only."""

from pathlib import Path
import csv

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from .evidence import NEW, FIVE, TASK, RATES, V, digest, interval, scale

INK = "#112E42"
MUTED = "#476071"
PALE = "#EEF3F5"
RULE = "#CDDAE0"
GREEN = "#00705E"
ORANGE = "#B14320"
BLUE = "#1766A5"
VIOLET = "#725199"
GOLD = "#C99021"
FONT = "DejaVu Sans"
WIDTH = 7.2


def style():
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": FONT,
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.axisbelow": True,
            "axes.titleweight": "bold",
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.fontsize": 7.7,
            "legend.frameon": False,
            "grid.color": RULE,
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.compression": 9,
            "svg.hashsalt": "review-study",
            "svg.fonttype": "path",
            "axes.unicode_minus": True,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def save(fig, folder, name, formats):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for kind in formats:
        metadata = {"Title": name.replace("_", " ").title(), "Creator": "Research report"}
        if kind == "pdf":
            metadata.update(CreationDate=None, ModDate=None)
        if kind == "svg":
            metadata["Date"] = None
        fig.savefig(folder / f"{name}.{kind}", dpi=300, metadata=metadata)
    plt.close(fig)


def header(ax, label, x=0, y=1.04, **kw):
    ax.text(
        x,
        y,
        label,
        weight="bold",
        ha="left",
        va="bottom",
        transform=ax.transAxes,
        fontsize=kw.get("size", 9),
        color=kw.get("color", INK),
    )


def span(values, pad=0.10):
    vals = [x for item in values if item is not None for x in item if x is not None]
    a = min([0, *vals])
    b = max([0, *vals])
    extra = pad * (b - a or 1)
    return a - extra, b + extra


def dot(ax, y, v, color=INK, shape="o", ms=4.7):
    if v is None or v[0] is None:
        return
    if v[1] is not None and v[2] is not None:
        ax.hlines(y, v[1], v[2], color=color, lw=1.35, zorder=2)
        ax.plot(v[1:], [y, y], "|", color=color, ms=4, mew=0.8)
    ax.plot(v[0], y, marker=shape, color=color, ms=ms, mec="white", mew=0.5, zorder=3)


def labels(ax, entries, cols=None, loc=(0, 1.03)):
    handles = [Line2D([0], [0], color=c, lw=1.3, marker=m, ms=4, label=n) for n, c, m in entries]
    return ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=loc,
        borderaxespad=0,
        ncol=cols or len(entries),
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.2,
    )


def paired(fig, box, rows, fields, colors, heads, foot, fmt=interval, pad=0.13):
    """Two side-by-side forests with aligned rows, identical scales and exact text columns."""
    x, y, w, h = box
    keys = [r[0] for r in rows]
    n = len(keys)
    lim = span([r[j] for r in rows for j in fields], pad)
    for idx, (field, color, head) in enumerate(zip(fields, colors, heads, strict=True)):
        ax = fig.add_axes((x + w * (0.19 + idx * 0.414), y, w * 0.197, h))
        ax.set(xlim=lim, ylim=(n - 0.48, -0.63))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.grid(axis="x")
        ax.axvline(0, lw=0.9, color=MUTED, zorder=1)
        ax.set_yticks([])
        ax.tick_params(axis="x", pad=4)
        header(ax, head, 0, 1.015, color=color)
        ax.text(
            1.10,
            1.022,
            "pp  [95% interval]",
            color=MUTED,
            fontsize=7.4,
            transform=ax.transAxes,
            va="bottom",
        )
        for j, (label, *_) in enumerate(rows):
            v = rows[j][field]
            strong = label.startswith("*")
            if strong:
                ax.axhspan(j - 0.43, j + 0.43, color=PALE, zorder=0)
            if not idx:
                ax.text(
                    -0.045,
                    j,
                    label.removeprefix("*"),
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    weight="bold" if strong else "normal",
                    fontsize=8,
                )
            dot(ax, j, v, color, "D" if strong else "o", 5.4 if strong else 4.9)
            ax.text(
                1.1,
                j,
                fmt(v),
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=7.45,
                color=color if strong else INK,
            )
    fig.text(x + w * 0.59, 0.026, foot, fontsize=7.8, ha="center", va="bottom", color=MUTED)


def panel(e):
    fig = plt.figure(figsize=(WIDTH, 2.53))
    rows = [(TASK[t], e.x1(t, "qwen"), e.x1(t, "olmo")) for t in FIVE]
    rows.append(("*Five tasks", e.x1(writer="qwen"), e.x1(writer="olmo")))
    paired(
        fig,
        (0.014, 0.192, 0.975, 0.694),
        rows,
        (1, 2),
        (BLUE, VIOLET),
        ("Qwen writer", "OLMo writer"),
        "Difference in correct decisions per input     ·     positive favors review",
    )
    return fig


def routing(e):
    fig = plt.figure(figsize=(WIDTH, 2.85))
    rows = [(TASK[t], e.v1(t, "qwen"), e.v1(t, "olmo")) for t in FIVE]
    rows += [
        ("*Original tasks", e.v1("old", "qwen"), e.v1("old", "olmo")),
        ("*New tasks", e.v1("new", "qwen"), e.v1("new", "olmo")),
    ]
    paired(
        fig,
        (0.014, 0.175, 0.975, 0.72),
        rows,
        (1, 2),
        (BLUE, VIOLET),
        ("Qwen writer", "OLMo writer"),
        "Difference at 10% review     ·     positive favors the value score",
    )
    return fig


def shifts(e):
    fig = plt.figure(figsize=(WIDTH, 2.69))
    rows = []
    for task in (*FIVE, "five_task"):
        d = e.decomposition(task)
        rows.append(
            (
                TASK.get(task, "*Five tasks"),
                d["review_minus_fresh_panel"]["net"],
                d["fresh_panel_minus_sample6"]["net"],
            )
        )
    paired(
        fig,
        (0.014, 0.18, 0.975, 0.69),
        rows,
        (1, 2),
        (GREEN, VIOLET),
        ("Drafts − unaided", "Unaided − sample"),
        "Same split trigger and natural verdicts     ·     equal weight for each writer",
    )
    return fig


def plot_series(ax, v, axis, c, tag, m, ci=True):
    x = np.asarray(axis)
    y = np.array([[np.nan] * 3 if a is None else a for a in v], float)
    if ci:
        ax.fill_between(x, y[:, 1], y[:, 2], facecolor=c, alpha=0.115, linewidth=0)
    ax.plot(x, y[:, 0], color=c, marker=m, label=tag, ms=4.6, mec="white", mew=0.5, lw=1.55)


def budgets(e):
    fig = plt.figure(figsize=(WIDTH, 2.82))
    keys = [
        ("value", "Review value", GREEN, "o"),
        ("risk", "Error risk", ORANGE, "s"),
        ("disagreement", "Split first", VIOLET, "D"),
        ("random", "Random", MUTED, "^"),
    ]
    m = e.route()
    xs = list(map(int, RATES))
    for i in range(2):
        ax = fig.add_axes((0.085 + i * 0.485, 0.205, 0.402, 0.545))
        ax.axvline(10, color=RULE, ls="--", lw=1.15, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.85, zorder=0)
        ax.grid(axis="y")
        if not i:
            header(ax, "A   Gain over stopping", y=1.088)
            for k, tag, c, mk in reversed(keys):
                plot_series(ax, [m["gain_pp"][b][k] for b in RATES], xs, c, tag, mk, False)
            labels(ax, [v[1:] for v in keys], loc=(-0.02, 1.26))
        else:
            header(ax, "B   Review value minus error risk", y=1.088)
            vals = [e.v1(budget=b) for b in RATES]
            plot_series(ax, vals, xs, BLUE, "Difference", "o")
            ax.set_ylim(*span(vals, 0.15))
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set(xlim=(0.82, 123), xlabel="Valid triples reviewed (%)", ylabel="Correct yield (pp)")
    return fig


def swaps(e):
    s = e.raw["swaps"]
    fig = plt.figure(figsize=(WIDTH, 2.45))
    rows = [
        ("Anchor draft", "frozen"),
        ("Unaided", "blind"),
        ("Draft + recovery", "recovered"),
        ("Unaided + recovery", "blind_recovered"),
    ]
    left = fig.add_axes((0.19, 0.20, 0.365, 0.575))
    right = fig.add_axes((0.59, 0.20, 0.201, 0.575))
    fields = [
        ("flip_changes", "Truth reversed", GREEN, "o"),
        ("sham_changes", "Truth preserved", ORANGE, "s"),
    ]
    for idx, ax in enumerate((left, right)):
        ax.set(ylim=(len(rows) - 0.5, -0.5))
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="x")
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("Changed verdicts (%)" if idx == 0 else "Difference (pp)")
    header(left, "A   Verdict changes", y=1.067)
    header(right, "B   Reversed − preserved", y=1.067)
    labels(left, [v[1:] for v in fields], loc=(0, 1.22))
    upper = max(100 * s[name][metric][2] for _, name in rows for metric, *_ in fields)
    left.set_xlim(-max(0.5, upper * 0.045), max(5, upper * 1.10))
    right.set_xlim(*span([scale(s[k]["difference"], 100) for _, k in rows], 0.13))
    for i, (label, sec) in enumerate(rows):
        left.text(
            -0.04,
            i,
            label,
            ha="right",
            va="center",
            transform=left.get_yaxis_transform(),
            fontsize=8,
        )
        if i == 2:
            for ax in (left, right):
                ax.axhline(1.5, color=RULE, lw=0.8)
        for j, (key, _, color, m) in enumerate(fields):
            dot(left, i - 0.12 + j * 0.24, scale(s[sec][key], 100), color, m)
        v = scale(s[sec]["difference"], 100)
        dot(right, i, v, BLUE)
        right.text(
            1.07,
            i,
            interval(v, d=2),
            va="center",
            ha="left",
            fontsize=7.7,
            transform=right.get_yaxis_transform(),
        )
    return fig


def frontier_items(started):
    # Each label anchors to the recorded observation. Offsets are display points.
    if started:
        return [
            ("writer3", "Stop", MUTED, 7, 2),
            ("fresh_llama", "Llama", BLUE, -9, 2),
            ("fresh_gemma", "Gemma", BLUE, -6, 6),
            ("fresh_mistral", "Mistral", BLUE, -7, 7),
            ("one_expert", "Phi", BLUE, -6, 3),
            ("stop5", "Stop early", ORANGE, 6, 6),
            ("sample6", "Sample six", ORANGE, -8, -6),
            ("review", "Review", GREEN, -8, -5),
            ("fresh_panel", "Panel", BLUE, -8, 9),
        ]
    return [
        ("llama_alone", "Llama", BLUE, 6, 9),
        ("mistral_alone", "Mistral", BLUE, 7, 1),
        ("writer1", "One sample", MUTED, 7, -3),
        ("gemma_alone", "Gemma", BLUE, 7, 6),
        ("expert_alone", "Phi", BLUE, -6, 5),
        ("panel_alone", "Panel", BLUE, -7, -6),
        ("review", "Review", GREEN, -6, 7),
    ]


def skyline(points):
    return {
        i
        for i, (x, y) in enumerate(points)
        if not any(u <= x and v >= y and (u < x or v > y) for u, v in points)
    }


def cost(e):
    fig = plt.figure(figsize=(WIDTH, 3.1))
    work = e.work()["policies"]
    scores = e.panel()["policies"]
    for panel_idx, started in enumerate((True, False)):
        ax = fig.add_axes((0.085 + 0.495 * panel_idx, 0.19, 0.39, 0.685))
        rows = frontier_items(started)
        baseline = work["writer3"]["usd"] if started else 0
        points = [
            ((work[k]["usd"] - baseline) * 1e6, scores[k]["correct"][0] * 10) for k, *_ in rows
        ]
        efficient = skyline(points)
        xs, ys = zip(*sorted(points[i] for i in efficient), strict=True)
        ax.step(xs, ys, where="post", color="#9bb3be", lw=1.35, zorder=1)
        ax.set(
            xlabel=("Additional" if started else "Total") + " USD per million inputs",
            ylabel="Correct per 1,000 inputs",
        )
        header(ax, "A   After three writer calls" if started else "B   From the start", y=1.06)
        ax.grid(True, ls=":", lw=0.6)
        ax.margins(0.11 if started else 0.18, 0.16)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for i, ((_, tag, color, dx, dy), point) in enumerate(zip(rows, points, strict=True)):
            marker = "D" if i in efficient else "o"
            ax.plot(*point, marker, color=color, ms=5.5, mec="white", mew=0.45, zorder=4)
            ax.annotate(
                tag,
                xy=point,
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.85,
                weight="bold" if i in efficient else "normal",
                color=color,
                va="center",
                ha="left" if dx > 0 else "right",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=2.8),
                bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.82),
            )
    return fig


def transitions(e):
    fig = plt.figure(figsize=(WIDTH, 2.75))
    a = fig.add_axes((0.227, 0.18, 0.407, 0.618))
    b = fig.add_axes((0.686, 0.18, 0.292, 0.618))
    rows = []
    for task in (*NEW, "new"):
        for s in ("value", "risk"):
            rows.append((task, s, e.route(task)["operating_10"][s]))
    max_flow = (
        max(max(m["corrected"][0], m["spoiled"][0] + m["lost"][0]) for _, _, m in rows) * 1110
    )
    max_flow = max(max_flow, 1.0)
    for ax in (a, b):
        ax.grid(axis="x")
        ax.set_yticks([])
        ax.axvline(0, color=MUTED, lw=0.7)
        ax.set_ylim(len(rows) - 0.37, -0.62)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for j in (1.5, 3.5, 5.5):
            ax.axhline(j, color=RULE, lw=0.5)
        ax.axhspan(5.53, 7.50, color=PALE, zorder=0)
    a.set_xlim(-max_flow, max_flow)
    b.set_xlim(*span([scale(m["net"], 1000) for _, _, m in rows], 0.15))
    header(a, "A   Changes to the writer’s verdict", y=1.065)
    header(b, "B   Net correct yield", y=1.065)
    for i, (task, s, m) in enumerate(rows):
        if i % 2:
            a.text(
                -0.194,
                i - 0.5,
                TASK.get(task, "Three tasks"),
                transform=a.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=7.3,
                weight="bold" if task == "new" else "normal",
            )
        a.text(
            -0.035,
            i,
            "Value" if s == "value" else "Risk",
            transform=a.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.3,
        )
        added, spoiled, lost = [m[k][0] * 1e3 for k in ("corrected", "spoiled", "lost")]
        a.barh(i, added, height=0.58, color=GREEN)
        a.barh(i, -spoiled, height=0.58, color=ORANGE)
        a.barh(i, -lost, left=-spoiled, height=0.58, color=GOLD)
        dot(
            b,
            i,
            scale(m["net"], 1000),
            INK if s == "value" else MUTED,
            shape="D" if s == "value" else "o",
            ms=4.6,
        )
    a.set_xlabel("Losses (−) and gains (+) per 1,000 inputs")
    b.set_xlabel("Difference per 1,000")
    labels(
        a,
        [
            ("Correct to wrong", ORANGE, "s"),
            ("Correct to deferred", GOLD, "s"),
            ("Wrong to correct", GREEN, "s"),
        ],
        loc=(-0.16, 1.22),
    )
    return fig


def calibration(e):
    fig = plt.figure(figsize=(WIDTH, 2.48))
    labels_and_colors = [
        (TASK[t], c, m) for t, c, m in zip(NEW, (BLUE, VIOLET, GREEN), ("o", "s", "D"), strict=True)
    ]
    for i, name in enumerate(("risk", "value")):
        ax = fig.add_axes((0.102 + i * 0.498, 0.217, 0.375, 0.515))
        header(ax, ("A   Writer error", "B   Change in correct yield")[i], y=1.075)
        pts = []
        for t, (title, c, m) in zip(NEW, labels_and_colors, strict=True):
            cells = e.route(t)["calibration"][name].get("deciles")
            if not cells:
                continue
            x, y = 100 * np.array(cells).T
            pts.extend([x, y])
            ax.plot(x, y, color=c, label=title, ls="none", mew=0.5, ms=4.8, marker=m, mec="white")
        if not pts:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "Too few eligible cases for deciles",
                ha="center",
                va="center",
                color=MUTED,
            )
            continue
        limits = span(pts, 0.07)
        ax.plot(limits, limits, color=MUTED, ls="--", lw=0.8, zorder=1)
        ax.set(
            xlim=limits,
            ylim=limits,
            xlabel=("Predicted risk (%)", "Predicted change (pp)")[i],
            ylabel=("Observed (%)", "Observed (pp)")[i],
        )
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(True)
        if not i:
            handles = [
                Line2D([0], [0], color=c, lw=0, marker=m, ms=4, label=n)
                for t, (n, c, m) in zip(NEW, labels_and_colors, strict=True)
                if e.route(t)["calibration"][name].get("deciles")
            ]
            handles.append(
                Line2D([0], [0], color=MUTED, lw=0.9, ls="--", label="Exact calibration")
            )
            ax.legend(
                handles=handles,
                loc="lower left",
                bbox_to_anchor=(-0.04, 1.27),
                ncol=4,
                borderaxespad=0,
                handlelength=1.1,
                handletextpad=0.45,
                columnspacing=1.5,
            )
    return fig


def consensus(e):
    """A majority of errors can be unanimous even at low risk given unanimity."""
    fig = plt.figure(figsize=(WIDTH, 3.55))
    a = fig.add_axes((0.217, 0.155, 0.314, 0.639))
    b = fig.add_axes((0.610, 0.155, 0.36, 0.639))
    rows = [(c, w, e.consensus(c, w)) for c in FIVE for w in ("qwen", "olmo")]
    for ax in (a, b):
        ax.grid(axis="x")
        ax.set_yticks([])
        ax.set_ylim(len(rows) - 0.42, -0.6)
        for j in (1.5, 3.5, 5.5, 7.5):
            ax.axhline(j, color=RULE, lw=0.55)
        for j in (2, 6):
            ax.axhspan(j - 0.48, j + 1.48, color=PALE, zorder=0)
    a.set(xlim=(-3, 103), xticks=range(0, 101, 25), xlabel="Share of cases (%)")
    b.set_xlim(*span([v[k + "_gain_pp"] for _, _, v in rows for k in ("value", "risk")], 0.07))
    b.axvline(0, color=MUTED, lw=0.72)
    b.set_xlabel("Gain over keeping consensus (pp)")
    b.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    header(a, "A   Reversing the denominator", y=1.21, size=8.6)
    header(b, "B   Review 10% of unanimous cases", y=1.21, size=8.6)
    for i, (c, w, d) in enumerate(rows):
        if i % 2 == 0:
            a.text(
                -0.205,
                i + 0.5,
                TASK[c],
                ha="right",
                va="center",
                fontsize=7,
                transform=a.get_yaxis_transform(),
            )
        a.text(
            -0.03,
            i,
            ("Qwen" if w == "qwen" else "OLMo"),
            ha="right",
            va="center",
            fontsize=7,
            transform=a.get_yaxis_transform(),
        )
        for name, delta, shape, color in (
            ("unanimous_given_error_pct", -0.12, "o", BLUE),
            ("error_given_unanimous_pct", 0.12, "D", ORANGE),
        ):
            if d[name] is not None:
                a.plot(d[name], i + delta, marker=shape, color=color, mec="white", mew=0.45, ms=4.9)
        for key, delta, shape, color in (("value", -0.15, "D", GREEN), ("risk", 0.15, "o", VIOLET)):
            dot(b, i + delta, d[key + "_gain_pp"], color, shape, 4.0)
    for ax, entries in (
        (a, [("Unanimous given error", BLUE, "o"), ("Error given unanimous", ORANGE, "D")]),
        (b, [("Review value", GREEN, "D"), ("Error risk", VIOLET, "o")]),
    ):
        handles = [
            Line2D([0], [0], marker=m, ms=4, color=c, lw=0 if ax is a else 1, label=s)
            for s, c, m in entries
        ]
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0, 1.014),
            borderaxespad=0,
            handlelength=1.25,
            labelspacing=0.2,
            handletextpad=0.45,
            fontsize=7.25,
        )
    return fig


def design(_e):
    """Protocol illustration, fixed at the predeclared populations and quotas."""
    from matplotlib.patches import Circle, Rectangle

    fig = plt.figure(figsize=(7.2, 2.72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 520), ylim=(196, 0))
    ax.set_axis_off()

    def put(x, y, s, size=8.5, c=INK, emph=False, align="left"):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=c,
            weight="bold" if emph else "normal",
            va="center",
            ha=align,
            linespacing=1.35,
        )

    def line(x1, y1, x2, y2, c=RULE, lw=0.85):
        ax.plot([x1, x2], [y1, y2], lw=lw, color=c, solid_capstyle="round", zorder=1)

    def arrow(x1, y1, x2, y2, c=INK):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>", lw=0.8, color=c, shrinkA=0, shrinkB=0, mutation_scale=7
            ),
        )

    def sample(x, y, ids, color):
        for k, j in enumerate(ids):
            cx = x + k * 16
            ax.add_patch(Circle((cx, y), 6.5, facecolor=color, edgecolor="none"))
            put(cx, y, str(j), 8, "white", True, "center")

    for x, tag, title, scope in (
        (
            4,
            "A",
            "Who gets the next three calls?",
            "Both writers   /   five tasks   /   all 20 starts",
        ),
        (
            273,
            "B",
            "Which questions get reviewed?",
            "OLMo   /   three new tasks   /   first three slots",
        ),
    ):
        put(x, 10, tag, 10, GREEN, True)
        put(x + 16, 10, title, 10.4, INK, True)
        put(x, 27, scope, 8.4, MUTED)
        line(x, 39, x + 242, 39)
    line(259, 4, 259, 191)

    sample(12, 59, [1, 2, 3], INK)
    put(59, 59, "Initial votes split", 9, emph=True)
    put(158, 59, "(example start)", 8.2, MUTED)
    line(12, 68, 12, 150, MUTED)
    for y in (92, 121, 150):
        arrow(12, y, 27, y, MUTED)
    sample(39, 92, [4, 5, 6], BLUE)
    sample(39, 121, ["B", "C", "A"], GREEN)
    sample(39, 150, ["A", "B", "C"], MUTED)
    for y, lab, detail, c in (
        (92, "Resample", "Vote on all six writer answers", BLUE),
        (121, "Review", "Give one draft to each reader", GREEN),
        (150, "Control", "Ask the same readers unaided", MUTED),
    ):
        put(86, y - 4.7, lab, 8.7, c, True)
        put(86, y + 5.4, detail, 8.2)
    line(4, 170, 246, 170)
    put(4, 183, "If all three agree, both rules keep the answer.", 8.4, INK)

    put(273, 59, "Rank valid triples within each task", 9, emph=True)
    for y, lab, detail, c in (
        (86, "Risk", "Writer error", BLUE),
        (115, "Value", "Net gain from review", GREEN),
    ):
        put(273, y - 5, lab, 8.7, c, True)
        put(273, y + 5.5, detail, 8.2)
        arrow(365, y, 378, y, c)
        for j in range(10):
            ax.add_patch(
                Rectangle(
                    (385 + j * 13, y - 6),
                    10.5,
                    12,
                    facecolor=c if j == 0 else "#DEE6E9",
                    edgecolor="none",
                )
            )
    arrow(390, 126, 390, 139, GREEN)
    line(402, 132, 510, 132, MUTED)
    line(402, 128, 402, 132, MUTED)
    line(510, 128, 510, 132, MUTED)
    put(389, 148, "Review", 8.4, GREEN, True, "center")
    put(457, 148, "Keep majority", 8.4, INK, True, "center")
    put(273, 148, "Same 10% quota", 8.5, INK)
    line(273, 170, 516, 170)
    put(273, 183, "Even a unanimous triple can be sent to review.", 8.4, INK)
    return fig


def replay(_):
    """Redraw the prior development control at the same scale as the current exhibits."""

    def records(name, expected, keys):
        path = V / "whitebox" / "results" / f"{name}.csv"
        if digest(path) != expected:
            raise ValueError(f"Changed development summary {name}")
        with path.open(encoding="utf-8", newline="") as stream:
            return {tuple(row[k] for k in keys): row for row in csv.DictReader(stream)}

    layer = records(
        "layers",
        "c177b0375efdc4a90a08f672088750e8256b0695f9c4df63cf9df8eb8599c517",
        ("corpus", "stratum", "layer"),
    )
    gain = records(
        "gain",
        "9e70a9be2f2c7b3de265eb8abd417fa68e4d224a3cb5191d31dacbaf4cc06393",
        ("corpus", "stratum", "contrast"),
    )
    fig = plt.figure(figsize=(WIDTH, 4.94))
    series = [("tabfact", GREEN, "o"), ("boolq", ORANGE, "^"), ("mean", INK, "D")]
    for j, (key, text) in enumerate(
        [
            ("cosine_1", "A   Residual cosine similarity"),
            ("conflict", "B   Opposing verdict margins (%)"),
        ]
    ):
        ax = fig.add_axes((0.082 + j * 0.49, 0.594, 0.393, 0.283))
        header(ax, text, x=-0.105, y=1.08, size=9.6)
        for task, color, marker in series[:2]:
            for group, ls in [("varying_text", "-"), ("split", (0, (3, 2)))]:
                x = np.arange(1, 37)
                y = [float(layer[task, group, str(k)][key]) * (100 if j else 1) for k in x]
                ax.plot(
                    x,
                    y,
                    marker=marker,
                    markevery=[4, 12, 20, 28, 35],
                    ms=4,
                    lw=1.38,
                    color=color,
                    ls=ls,
                    clip_on=False,
                )
        ax.set(xlim=(1, 36), xticks=[1, 6, 12, 18, 24, 30, 36], xlabel="Decoder block")
        ax.set(
            ylim=((-1, 101) if j else (0.875, 1.002)),
            yticks=([0, 25, 50, 75, 100] if j else [0.88, 0.91, 0.94, 0.97, 1.0]),
        )
        ax.tick_params(labelsize=8.7)
        ax.grid(axis="y")
    ax = fig.add_axes((0.312, 0.106, 0.654, 0.301))
    header(ax, "C   Predicting unanimous errors", x=-0.412, y=1.07, size=9.6)
    items = [
        ("final_vs_confidence", "Final vs. confidence"),
        ("final_vs_midpoint", "Final vs. middle layer"),
        ("final_vs_prompt", "Final vs. prompt"),
        ("geometry_vs_confidence", "Variation vs. confidence"),
    ]
    for j, (key, _) in enumerate(items):
        if j % 2:
            ax.axhspan(j - 0.5, j + 0.5, color=PALE, zorder=0)
        for (task, color, marker), offset in zip(series, (-0.234, 0, 0.234), strict=True):
            item = gain[task, "unanimous", key]
            values = [1000 * float(item[b]) for b in ("mean", "low", "high")]
            dot(ax, j + offset, values, color, marker, 4.6)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(items)), labels=[a for key, a in items])
    ax.set(
        ylim=(len(items) - 0.51, -0.48),
        xlabel="Brier loss reduction × 1,000",
        xticks=np.arange(-1, 7),
    )
    ax.tick_params(labelsize=8.7)
    ax.grid(axis="x")
    fig.legend(
        handles=[
            Line2D([], [], color=color, marker=m, linestyle="none", ms=5, label=label)
            for (_, color, m), label in zip(series, ["TabFact", "BoolQ", "Equal mean"], strict=True)
        ]
        + [
            Line2D([], [], color=MUTED, ls=ls, label=t)
            for ls, t in (("-", "Unanimous, varied text"), ("--", "Split"))
        ],
        loc="upper center",
        bbox_to_anchor=(0.50, 1.011),
        ncols=5,
        fontsize=8.4,
        handletextpad=0.38,
        columnspacing=1.55,
        handlelength=1.6,
    )
    return fig


ART = dict(
    replay=replay,
    design=design,
    panel=panel,
    shifts=shifts,
    cost=cost,
    routing=routing,
    budgets=budgets,
    swaps=swaps,
    transitions=transitions,
    calibration=calibration,
    consensus=consensus,
)


def render(e, folder, formats=("pdf", "png")):
    style()
    for name, fn in ART.items():
        save(fn(e), folder, name, formats)
