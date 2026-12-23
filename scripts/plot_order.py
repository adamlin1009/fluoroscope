"""Show error rates by position and paired differences from the order study."""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

TRUTHS = {"NO": ("False approvals", 54), "YES": ("False rejections", 49)}
GROUPS = {"all": "24 adapters", "base": "Base model"}
CHANGE = "last_minus_early"
INK, GRAY, BLUE, ORANGE = "#162C40", "#536C7C", "#00679A", "#BB4C08"


def read_effects(source):
    """Require each plotted change to equal the paired difference of the raw rates."""
    rows = {}
    with source.open(newline="") as f:
        for r in csv.DictReader(f):
            if (
                r["metric"] != "error"
                or r["block"] != "mean"
                or r["group"] not in GROUPS
            ):
                continue
            key = r["truth"], r["group"], r["position"]
            if key in rows:
                raise ValueError(f"Duplicate error estimate {key}")
            rows[key] = r
    if rows.keys() != set(product(TRUTHS, GROUPS, ("1", "2", "3", CHANGE))):
        raise ValueError("Incomplete position or contrast coverage")
    data = {}
    for truth, group in product(TRUTHS, GROUPS):
        rates = []
        n = TRUTHS[truth][1]
        for pos in "123":
            row = rows[truth, group, pos]
            decisions, errors = int(row["decisions"]), int(row["errors"])
            if (
                decisions != 8 * n * (24 if group == "all" else 1)
                or not 0 <= errors <= decisions
                or not np.isclose(
                    100 * errors / decisions, float(row["effect_pp"]), atol=1e-9, rtol=0
                )
            ):
                raise ValueError(f"Invalid error rate for {truth}/{group}/{pos}")
            rates.append(100 * errors / decisions)
        row = rows[truth, group, CHANGE]
        delta = float(row["effect_pp"])
        if not np.isclose(delta, rates[2] - np.mean(rates[:2]), atol=1e-9, rtol=0):
            raise ValueError(f"Invalid contrast for {truth}/{group}")
        intervals = {}
        for unit in ("table", "block"):
            bounds = [row[f"{unit}_{side}_pp"] for side in ("lower", "upper")]
            if group == "base" and unit == "block":
                if any(bounds):
                    raise ValueError("The base model has no training blocks")
                continue
            lo, hi = map(float, bounds)
            if not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError(f"Invalid {unit} interval for {truth}/{group}")
            intervals[unit] = lo, hi
        data[truth, group] = rates, delta, intervals
    return data


def _row(fig, ax, y, group, data):
    rates, delta, intervals = data
    style = {
        "va": "center",
        "size": 10,
        "weight": "bold" if group == "all" else "normal",
    }
    fig.text(0.211, y, GROUPS[group], **style)
    for x, rate in zip((0.366, 0.45, 0.534), rates, strict=True):
        fig.text(x, y + 0.008, f"{rate:.2f}%", ha="center", **style)
        for frac, color in ((1, "#E0E9EE"), (rate / 100, GRAY)):
            fig.add_artist(
                Line2D(
                    [x - 0.029, x - 0.029 + 0.058 * frac],
                    [y - 0.022] * 2,
                    lw=2.8,
                    color=color,
                    solid_capstyle="butt",
                )
            )
    signed = f"{delta:+.2f}".replace("-", "−") if abs(delta) >= 0.005 else "0.00"
    fig.text(0.655, y, signed, ha="right", **style)
    trans = blended_transform_factory(ax.transData, fig.transFigure)
    for unit, bounds in intervals.items():
        location = y + (0.019 if unit == "table" else -0.019)
        ax.plot(
            bounds,
            [location] * 2,
            "|-",
            transform=trans,
            color=ORANGE if unit == "table" else BLUE,
            ms=7,
            mew=1.5,
            lw=2,
        )
    ax.plot(
        delta,
        y,
        "D" if group == "all" else "s",
        transform=trans,
        color=INK,
        ms=6.5,
        mew=0.8,
        mec="white",
        zorder=3,
    )


def plot(source: Path, out: Path):
    data = read_effects(source)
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
        fig = Figure(figsize=(11.7, 5.9), facecolor="white")
        fig.text(
            0.038,
            0.907,
            "Are errors more frequent when the misleading run appears last?",
            size=16,
            weight="bold",
        )
        fig.text(
            0.038,
            0.844,
            "Qwen3-8B   ·   One of three runs favors the method with the lower mean. We tested all six orders on each table.",
        )
        fig.text(
            0.45,
            0.746,
            "Position of the misleading run",
            ha="center",
            weight="bold",
            size=11,
        )
        fig.text(
            0.79,
            0.746,
            "Last minus earlier (percentage points)",
            ha="center",
            weight="bold",
            size=11,
        )
        for x, label in zip(
            (0.366, 0.45, 0.534), ("First", "Second", "Last"), strict=True
        ):
            fig.text(x, 0.687, label, ha="center", size=9.5, color=GRAY)
        fig.text(0.038, 0.687, "Error", color=GRAY, size=9.5)
        fig.text(0.211, 0.687, "Reviewer", color=GRAY, size=9.5)
        fig.text(0.655, 0.687, "Change", color=GRAY, size=9.5, ha="right")
        ax = fig.add_axes([0.69, 0.25, 0.27, 0.41])
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=9, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D9E3E9", lw=0.6)
        ax.axvline(0, color=GRAY, lw=1, ls=(0, (4, 3)))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=0.09)
        for y in (0.66, 0.455, 0.25):
            fig.add_artist(Line2D([0.038, 0.96], [y, y], color="#C6D5DC", lw=0.8))
        for truth, center in (("NO", 0.5575), ("YES", 0.3525)):
            title, n = TRUTHS[truth]
            fig.text(0.038, center + 0.01, title, weight="bold", size=11)
            fig.text(0.038, center - 0.035, f"{n} tables", size=9.5, color=GRAY)
            for group, offset in (("all", 0.049), ("base", -0.049)):
                _row(fig, ax, center + offset, group, data[truth, group])
        fig.legend(
            handles=[
                Line2D(
                    [], [], marker="D", ms=5.5, ls="", color=INK, label="Adapter mean"
                ),
                Line2D(
                    [], [], marker="s", ms=5.5, ls="", color=INK, label="Base model"
                ),
                Line2D([], [], color=ORANGE, lw=2, label="95% paired table bootstrap"),
                Line2D(
                    [],
                    [],
                    color=BLUE,
                    lw=2,
                    label="95% t interval across six training blocks",
                ),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.105),
            ncols=4,
            frameon=False,
            fontsize=9.5,
            columnspacing=1.5,
            handletextpad=0.6,
        )
        fig.text(
            0.038,
            0.075,
            "Change = error rate in the last position − average rate in the first two positions. Each table contributes equally.",
            size=9.5,
        )
        fig.text(
            0.038,
            0.036,
            "Rate bars span 0–100%. Intervals vary tables or training blocks separately. Only the adapters have repeated training blocks.",
            size=9,
            color=GRAY,
        )
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "order.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "order.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("effects_csv", type=Path)
    cli.add_argument("out_dir", type=Path)
    args = cli.parse_args()
    plot(args.effects_csv, args.out_dir)
