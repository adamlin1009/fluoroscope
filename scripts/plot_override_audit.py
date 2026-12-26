"""Render the controlled stress test and assumption sensitivity from saved CSVs."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from override_audit import CELLS, DEVIATIONS, KEY
from plot_calibration import GRID, INK, MUTED, export, number, read

TEAL = "#006F62"
CLAY = "#AB411B"


def axis(ax, ticks):
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, labelcolor=MUTED, pad=5, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.axvline(0, color=INK, linewidth=1, zorder=1)


def figure(tables, out):
    rows = [r for r in read(tables / "errors.csv") if r["advice"] == "largest"]
    bounds = [
        r
        for r in read(tables / "bounds.csv")
        if r["advice"] == "largest"
        and r["calibration"] == "synthetic"
        and r["rule"] == "separate"
        and r["balanced"] == "1"
    ]
    if len(rows) != 4 or len(bounds) != 5 or any(r["feasible"] != "1" for r in bounds):
        raise ValueError("Missing planned comparisons")
    fig = Figure(figsize=(10.6, 7.1), facecolor="white")

    def label(x, y, s, size=10.2, color=INK, bold=False, **kwargs):
        fig.text(
            x,
            y,
            s,
            size=size,
            color=color,
            weight="bold" if bold else "normal",
            **kwargs,
        )

    label(
        0.033,
        0.936,
        "Can reversing a hint reveal the cost of overruling it?",
        16,
        bold=True,
    )
    label(
        0.033,
        0.885,
        "The largest single-run difference picks the winner 75% of the time. Its errors depend on the table.",
        10.6,
        MUTED,
    )
    label(
        0.033, 0.818, "A    Accuracy change from reviewing this advice", 11.5, bold=True
    )
    label(0.747, 0.818, "Audit", 10, CLAY, True)
    label(0.853, 0.818, "With labels", 10, TEAL, True)
    keys = [
        ("measurements", "separate"),
        ("measurements", "shown"),
        ("synthetic", "separate"),
        ("synthetic", "shown"),
    ]
    by_key = {(r["calibration"], r["rule"]): r for r in rows}
    names = (
        "Measurements · separate",
        "Measurements · shown",
        "Synthetic · separate",
        "Synthetic · shown",
    )
    ax = fig.add_axes([0.311, 0.566, 0.386, 0.225])
    ax.set_xlim(-15.2, 0.65)
    ax.set_ylim(-0.5, 3.5)
    axis(ax, [-15, -12, -9, -6, -3, 0])
    ax.axhspan(0.56, 1.44, color="#edf5f8", zorder=0)
    for i, k in enumerate(keys):
        y = 3 - i
        row = by_key[k]
        pred, actual = float(row["estimate_pp"]), float(row["gain_pp"])
        ax.plot([pred, actual], [y, y], lw=1.5, color=MUTED)
        ax.plot(pred, y, marker="D", ms=6, color=CLAY)
        ax.plot(actual, y, marker="o", ms=6.5, color=TEAL)
        pos = 0.566 + 0.225 * (y + 0.5) / 4
        label(0.033, pos, names[i], 10, INK, i == 2, va="center")
        for x, val, c in ((0.747, pred, CLAY), (0.853, actual, TEAL)):
            label(x, pos, number(val), 10.2, c, i == 2, va="center")
    label(
        0.033,
        0.467,
        "B    Same observed decisions, different assumptions",
        11.5,
        bold=True,
    )
    label(0.033, 0.427, "Maximum deviation", 9.5, MUTED)
    label(0.311, 0.427, "Compatible change in accuracy", 9.5, MUTED)
    label(0.747, 0.427, "Range in points", 9.5, MUTED)
    ax = fig.add_axes([0.311, 0.151, 0.386, 0.262])
    ax.set_xlim(-19.2, 19.2)
    ax.set_ylim(-0.5, 4.5)
    axis(ax, [-15, -10, -5, 0, 5, 10, 15])
    for i, r in enumerate(bounds):
        y = 4 - i
        a, b = float(r["lower_pp"]), float(r["upper_pp"])
        pos = 0.151 + 0.262 * (y + 0.5) / 5
        label(
            0.033,
            pos,
            ("None", "5 points", "10 points", "25 points", "Unrestricted")[i],
            10,
            INK,
            i == 2,
            va="center",
        )
        if i == 0:
            ax.plot(a, y, marker="D", ms=6, color=CLAY)
            txt = number(a)
        else:
            ax.plot([a, b], [y, y], lw=2.4, color=INK, marker="|", mew=1.4, ms=7)
            txt = f"[{number(a)}, {number(b)}]"
        label(0.747, pos, txt, 10, INK, i == 2, va="center")
    label(
        0.033,
        0.059,
        "Both panels use percentage points relative to following the hint. Negative values mean review caused more errors.",
        9.6,
    )
    label(
        0.033,
        0.025,
        "B uses the highlighted rule in A. Ranges vary conditional hint accuracy at fixed overall accuracy and equal truth shares.",
        9.3,
        MUTED,
    )
    export(fig, out, "override_audit")


def explorer(tables, path):
    """Build a network-free viewer using the same saved numbers as the report."""
    data = {}

    def keyed(name):
        for row in read(tables / (name + ".csv")):
            yield "/".join(row[k] for k in KEY), row

    for key, row in keyed("estimates"):
        data[key] = {
            "q": float(row["q"]),
            "d": float(row["actual_override"]),
            "c": float(row["opposite_override"]),
            "estimate": float(row["estimate_pp"]),
            "bounds": [[False] * len(DEVIATIONS) for _ in range(2)],
            "power": {},
        }
    for key, row in keyed("bounds"):
        b = data[key]["bounds"][int(row["balanced"])]
        i = DEVIATIONS.index(float(row["delta"]))
        if b[i] is not False:
            raise ValueError("Duplicate bound")
        b[i] = (
            [float(row["lower_pp"]), float(row["upper_pp"])]
            if row["feasible"] == "1"
            else None
        )
    for key, row in keyed("observed"):
        data[key]["mass"] = [float(row[c]) for c in CELLS]
    for key, row in keyed("errors"):
        data[key]["gain"] = float(row["gain_pp"])
    for key, row in keyed("dependence"):
        data[key]["dev"] = float(row["max_deviation"])
    for key, row in keyed("labels"):
        data[key]["power"][row["labels"]] = [
            float(row["correct_sign_power"]),
            float(row["expected_records"]),
        ]
    if len(data) != 16 or any(
        len(v["power"]) != 6
        or len(v) != 9
        or any(b is False for g in v["bounds"] for b in g)
        for v in data.values()
    ):
        raise ValueError("Incomplete viewer data")
    template = Path(__file__).with_name("override_explorer.html").read_text()
    encoded = json.dumps(
        data, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).replace("<", r"\u003c")
    path.write_text(template.replace("__AUDIT_DATA__", encoded))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        figure(args.tables, args.out)
    explorer(args.tables, args.out / "explorer.html")
