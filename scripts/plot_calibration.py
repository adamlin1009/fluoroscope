"""Publication figures for the calibration study from its verified CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK = "#152f46"
MEAS = "#006F91"
SYN = "#B84A19"
MUTED = "#446076"
GRID = "#d9e5eb"


def export(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, metadata={"Creator": "Fluoroscope"})


def read(source):
    with source.open() as f:
        return list(csv.DictReader(f))


def axes(ax):
    ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="x", lw=0.7, color=GRID)
    ax.axvline(0, color="#728896", lw=1.1, zorder=1)
    ax.set_yticks([])
    ax.set_xlabel("Percentage points", size=10, color=MUTED, labelpad=7)


def number(x):
    return f"{x:+.2f}".replace("-", "−")


def primary(root, out):
    data = {(r["contrast"], r["group"]): r for r in read(root / "contrasts.csv")}
    fig = Figure(figsize=(10.6, 5.9), facecolor="white")
    fig.text(
        0.034,
        0.928,
        "Does calibration change the value of separating the hint?",
        size=15.5,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.034,
        0.868,
        "Both procedures use the same 75% reliable hint. Only one lets the model read it while evaluating the table.",
        size=10.5,
        color=MUTED,
    )
    rows = [
        (8.6, "A_measurements", "overall", "Published measurements"),
        (7.6, "A_synthetic", "overall", "Synthetic comparisons"),
        (6.6, "C", "overall", "Difference between sources"),
        (4.7, "C", "majority_right", "Majority agrees with mean"),
        (3.7, "C", "majority_wrong", "Majority disagrees"),
        (2.7, "C", "gap1", "Close comparison"),
        (1.7, "C", "gap9", "Clear comparison"),
        (0.7, "C", "original", "Familiar wording"),
        (-0.3, "C", "paraphrase", "New wording"),
    ]
    ax = fig.add_axes([0.331, 0.181, 0.37, 0.598])
    ax.set_ylim(-0.95, 9.18)
    axes(ax)
    ax.axhspan(6.13, 7.08, color="#edf5f8", zorder=0)
    for x, label in (
        (0.034, "Calibration source"),
        (0.331, "Accuracy gain from separating the hint"),
        (0.732, "Estimate and 95% interval"),
    ):
        fig.text(x, 0.797, label, fontsize=10, weight="bold", color=INK)
    for x, label in ((0.034, "Target subset"), (0.331, "Difference between sources")):
        fig.text(
            x,
            0.181 + 0.598 * (5.51 + 0.95) / 10.13,
            label,
            size=9.7,
            color=INK,
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )
    for y, key, group, label in rows:
        rec = data[key, group]
        mean, lo, hi = (
            float(rec[k]) for k in ("mean_pp", "joint_lower", "joint_upper")
        )
        primary = key == "C" and group == "overall"
        color = {
            "A_measurements": MEAS,
            "A_synthetic": SYN,
            "C": INK if primary else MUTED,
        }[key]
        ax.errorbar(
            mean,
            y,
            xerr=[[mean - lo], [hi - mean]],
            fmt="D" if primary else "o",
            zorder=4,
            capsize=3,
            ms=6 if group == "overall" else 4.7,
            color=color,
            lw=1.7,
        )
        for x, text in (
            (0.034, label),
            (0.732, f"{number(mean)}   [{number(lo)}, {number(hi)}]"),
        ):
            fig.text(
                x,
                0.181 + 0.598 * (y + 0.95) / 10.13,
                text,
                va="center",
                size=10.4 if group == "overall" else 9.8,
                weight="bold" if primary else "normal",
                color=color,
            )
    ax.margins(x=0.09)
    fig.text(
        0.034,
        0.06,
        "Difference = gain with measurement calibration minus gain with synthetic calibration. The bold row is the planned test.",
        size=9.2,
        color=INK,
    )
    fig.text(
        0.034,
        0.024,
        "Qwen3-8B   •   6 training blocks   •   240 fresh families   •   Intervals resample blocks, both calibration sources and target cases",
        size=9,
        color=MUTED,
    )
    export(fig, out, "calibration")


def allocation(root, out):
    records = read(root / "allocations.csv")
    fig = Figure(figsize=(10.6, 5.4), facecolor="white")
    fig.text(
        0.034,
        0.921,
        "How much does the location of misleading hints matter?",
        size=15.5,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.034,
        0.856,
        "Each row keeps hint accuracy at 75% overall. The decision rules stay fixed while the error rates in four groups change.",
        size=10.2,
        color=MUTED,
    )
    ax = fig.add_axes([0.485, 0.215, 0.472, 0.548])
    ax.set_ylim(-0.65, 6.8)
    axes(ax)
    ax.axhspan(5.48, 6.55, color="#edf5f8", zorder=0)
    cols = ("wrong_close", "wrong_clear", "right_close", "right_clear")
    for x, label in (
        (0.116, "Majority disagrees"),
        (0.339, "Majority agrees"),
        (0.72, "Accuracy gain from separating the hint"),
    ):
        fig.text(x, 0.776, label, ha="center", size=10.5, color=INK, weight="bold")
    positions = [0.067, 0.171, 0.286, 0.39]
    for x, label in zip(positions, ("Close", "Clear", "Close", "Clear"), strict=True):
        fig.text(x, 0.734, label, ha="center", size=9.8, color=MUTED)
    for j, rec in enumerate(records):
        y = 6 - j
        for x, k in zip(positions, cols, strict=True):
            pct = 100 * float(rec[k])
            txt = INK if pct < 100 else MUTED
            fig.text(
                x,
                0.215 + 0.548 * (y + 0.65) / 7.45,
                f"{pct:.0f}%",
                size=10,
                ha="center",
                va="center",
                color=txt,
                weight="bold" if pct == 50 else "normal",
            )
        for i, (source, shape, name, color) in enumerate(
            (
                ("measurements", "o", "Measurement calibration", MEAS),
                ("synthetic", "s", "Synthetic calibration", SYN),
            )
        ):
            x = float(rec[source + "_A_pp"])
            ax.plot(
                x,
                y + (0.12 if i == 0 else -0.12),
                marker=shape,
                color=color,
                ms=6,
                label=name if j == 0 else None,
            )
    ax.margins(x=0.12)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.018, 0.078),
        frameon=False,
        ncol=2,
        fontsize=9.6,
        labelcolor=INK,
        handletextpad=0.2,
    )
    fig.text(
        0.034,
        0.043,
        "Hint accuracy by majority vote and mean gap. The six alternatives bound the effect for cell accuracies from 50% to 100%.",
        color=MUTED,
        size=9.5,
    )
    export(fig, out, "allocations")


def utility(root, out):
    """Show how an equally sized, within-population calibration changes both outcomes."""
    fig = Figure(figsize=(11.2, 5.5), facecolor="white")
    fig.text(
        0.032,
        0.923,
        "Does a second opinion improve on the hint alone?",
        size=16,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.032,
        0.857,
        "Same test cases, same 75% reliable hint. Only the mix of calibration examples changes. Positive values favor adding the reviewer.",
        size=10.2,
        color=MUTED,
    )
    y0, height = 0.221, 0.539

    def yloc(y):
        return y0 + height * y / 6

    labels = (
        ("aligned", "Always agrees"),
        ("mixed", "Half agree"),
        ("opposed", "Always disagrees"),
    )
    for x, text in [
        (0.032, "Majority in calibration"),
        (0.214, "Hint"),
        (0.31, "Accuracy gain"),
        (0.657, "Reduction in log loss"),
    ]:
        fig.text(x, 0.781, text, size=10.3, weight="bold", color=INK)
    for col, (file, key, unit, lo, hi, x, digits) in enumerate(
        [
            (
                "utility_intervals.csv",
                "mean_pp",
                "Percentage points",
                -5.15,
                1.05,
                0.31,
                2,
            ),
            (
                "loss_intervals.csv",
                "nats_saved",
                "Nats per judgment",
                -0.085,
                0.035,
                0.657,
                3,
            ),
        ]
    ):
        data = {(r["contrast"], r["rule"]): r for r in read(root / file)}
        ax = fig.add_axes([x, y0, 0.243, height])
        ax.set_ylim(0, 6)
        axes(ax)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel(unit, size=10, color=MUTED, labelpad=7)
        ax.axhspan(2, 4, color="#ecf6f5", zorder=0)
        for j, (src, group) in enumerate(labels):
            center = 5 - 2 * j
            if col == 0:
                fig.text(
                    0.032,
                    yloc(center),
                    group,
                    size=10.2,
                    va="center",
                    color=INK,
                    weight="bold" if j == 1 else "normal",
                )
            for name, marker, offset, color in [
                ("separate", "o", 0.35, "#006C60"),
                ("shown", "s", -0.35, "#6A449F"),
            ]:
                y = center + offset
                row = data[src + "_minus_hint", name]
                m, lower, upper = [float(row[c]) for c in (key, "lower", "upper")]
                if not lo < lower <= m <= upper < hi:
                    raise ValueError("Interval would be clipped")
                ax.errorbar(
                    m,
                    y,
                    xerr=[[m - lower], [upper - m]],
                    fmt=marker,
                    color=color,
                    lw=1.6,
                    ms=5.7,
                    capsize=3,
                    zorder=3,
                )
                if col == 0:
                    fig.text(
                        0.214,
                        yloc(y),
                        name.capitalize(),
                        va="center",
                        size=10,
                        color=color,
                    )
                fig.text(
                    x + 0.257,
                    yloc(y),
                    f"{m:+.{digits}f}".replace("-", "−"),
                    va="center",
                    size=10.2,
                    color=color,
                    weight="bold" if j == 1 else "normal",
                )
    fig.text(
        0.032,
        0.075,
        "Majority means winning at least two of three runs. Agreement refers to whether that winner also has the higher mean.",
        size=9.4,
        color=INK,
    )
    fig.text(
        0.032,
        0.032,
        "Exploratory   •   Qwen3-8B adapters   •   5 development folds   •   95% paired intervals over 240 families and 6 training blocks",
        size=9.2,
        color=MUTED,
    )
    export(fig, out, "utility")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        primary(args.tables, args.out)
        allocation(args.tables, args.out)
        utility(args.tables, args.out)
