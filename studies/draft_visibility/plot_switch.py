"""Rebuild the public figure from aggregate CSV only."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK, TEAL, ORANGE, LIGHT = "#142d45", "#00746b", "#ae491f", "#e1e8ec"


def figure(output):
    with (HERE / "results/switch.csv").open() as f:
        data = {
            (r["task"], r["weight"], r["measure"]): tuple(
                float(r[k]) for k in ("point", "lower", "upper")
            )
            for r in csv.DictReader(f)
            if r["writer"] == "equal" and r["channel"] == "original"
        }

    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.axisbelow": True,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(8.25, 4.6))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.155,
        right=0.965,
        bottom=0.18,
        top=0.83,
        hspace=1.27,
        wspace=0.84,
        width_ratios=[1.04, 1],
    )
    a, b, c = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    def dots(ax, spec, xticks, title, unit, signed=False):
        ax.set_yticks(range(len(spec)), [u[0] for u in spec])
        ax.set_xticks(xticks)
        ax.set_ylim(len(spec) - 0.47, -0.53)
        ax.tick_params(length=0, pad=4)
        ax.grid(axis="x", color=LIGHT, linewidth=0.7)
        ax.axvline(0, color="#8fa1ad", lw=0.9)
        ax.set_title(title, loc="left", weight="bold", fontsize=10.4, pad=8)
        ax.set_xlabel(unit, labelpad=6, fontsize=8.6)
        for i, (_, point, col, marker) in enumerate(spec):
            x, low, h = point
            ax.errorbar(
                x, i, xerr=[[x - low], [h - x]], fmt=marker, color=col, ms=5.8, capsize=3, lw=1.5
            )
            tag = (f"{x:+.1f}" if signed else f"{x:.1f}").replace("-", "−")
            ax.annotate(
                tag,
                (h, i),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.4,
                color=col,
                fontweight="bold",
            )

    names = {
        "tabfact": "TabFact",
        "boolq": "BoolQ",
        "semtab": "SEM-TAB",
        "scitail": "SciTail",
        "ruletaker": "RuleTaker",
        "equal": "Pooled",
    }
    dots(
        a,
        [
            (
                name,
                data[k, "split", "signed"],
                INK if k == "equal" else TEAL,
                "D" if k == "equal" else "o",
            )
            for k, name in names.items()
        ],
        [0, 10, 20, 30, 40],
        "A   Net movement with the swap",
        "Toward minus against (percentage points)",
    )
    a.set_xlim(-0.8, 45.8)
    dots(
        b,
        [
            (label, data["equal", "three_each", k], col, mark)
            for label, k, col, mark in [
                ("Opposite", "reverse", TEAL, "o"),
                ("Same", "same_reverse", INK, "s"),
            ]
        ],
        [0, 10, 20, 30],
        "B   Did the panel reverse?",
        "Issued reversals (%) on 3–3 banks",
    )
    b.set_xlim(-0.8, 38)
    dots(
        c,
        [
            (label, data["equal", "split", k], col, mark)
            for label, k, col, mark in [
                ("Right", "right_change", TEAL, "o"),
                ("Wrong", "wrong_change", ORANGE, "s"),
            ]
        ],
        [-15, 0, 15],
        "C   Writer majority and yield",
        "Change vs. unaided (percentage points)",
        True,
    )
    c.set_xlim(-20, 23)
    fig.text(
        0.025,
        0.945,
        "When one reviewer receives a different draft",
        fontsize=14.6,
        fontweight="bold",
    )
    fig.text(
        0.025,
        0.038,
        "Archived review calls  /  Same question and two fixed reader responses  /  95% paired source intervals",
        color="#445d70",
        fontsize=8.8,
    )
    for extension in ("pdf", "png"):
        fig.savefig(
            output / f"switch.{extension}",
            dpi=300,
            metadata={"CreationDate": None, "ModDate": None} if extension == "pdf" else None,
        )
    plt.close(fig)


if __name__ == "__main__":
    import sys

    figure(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results")
