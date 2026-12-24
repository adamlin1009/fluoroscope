"""Draw paired ranking and verdict instability for the four-layout study."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

MODELS = {
    "qwen": "Qwen3-8B",
    "gemma": "Gemma 2 9B IT",
    "llama": "Llama 3.1 8B Instruct",
}
INK, GREY = "#152d43", "#435e71"
BLUES = LinearSegmentedColormap.from_list("rank", ["#9d390e", "#f7f5ef", "#005881"])


def plot(path, out):
    with path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    effects = {
        (r["model"], r["metric"]): tuple(
            100 * float(r[k]) for k in ("mean", "lower", "upper")
        )
        for r in records
    }
    if len(effects) != len(records):
        raise ValueError("Repeated effect")
    labels = {
        k: label + (" †" if effects[k, "agreement_accuracy"][0] < 80 else "")
        for k, label in MODELS.items()
    }
    fig = Figure(figsize=(8.4, 6.0))

    def title(y, label, caption):
        fig.text(0.025, y, label, color=INK, size=12.5, weight="bold")
        fig.text(0.025, y - 0.045, caption, color=GREY, size=9.4)

    title(
        0.945,
        "A    Ranking the true claim when the benchmarks disagree",
        "Each cell gives credit for scoring the true claim above its false counterpart. Ties earn half credit.",
    )
    for i, (model, label) in enumerate(labels.items()):
        ax = fig.add_axes([0.197 + 0.265 * i, 0.617, 0.252, 0.162])
        ax.set_axis_off()
        ax.set_title(label, size=10, color=INK, weight="bold", pad=21)
        for j, side in enumerate(("left", "right")):
            x = 0.25 + j / 2
            ax.text(x, 1.06, f"Wins {side}", ha="center", color=GREY, size=9)
            for k, row in enumerate(("first", "second")):
                y = 0.75 - k / 2
                v = effects[model, f"rank_{row}_{side}"][0]
                if i == j == 0:
                    ax.text(
                        -0.075,
                        y,
                        f"{row.title()} row",
                        ha="right",
                        va="center",
                        color=INK,
                        size=9.5,
                    )
                ax.add_patch(
                    Rectangle(
                        (x - 0.25, y - 0.25),
                        0.5,
                        0.5,
                        fc=BLUES(v / 100),
                        ec="white",
                        lw=1.4,
                    )
                )
                ax.text(
                    x,
                    y,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    size=11,
                    weight="bold",
                    color=INK if abs(50 - v) < 30 else "white",
                )
    fig.text(
        0.025,
        0.572,
        "Rows and winning columns refer to the claimed method. Each cell pools 384 header swaps.",
        size=8.8,
        color=GREY,
    )

    title(
        0.49,
        "B    How often does moving the same evidence change a verdict?",
        "Each table appears in four layouts with the same correct answer. A change means the verdicts differ.",
    )
    ax = fig.add_axes([0.25, 0.16, 0.47, 0.23])
    ax.set(xlim=(-2, 102), ylim=(-0.5, 2.5))
    ax.spines[:].set_visible(False)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    ax.set_yticks([2, 1, 0], labels.values())
    ax.tick_params(length=0, labelsize=9.3, colors=INK, pad=6)
    ax.grid(axis="x", color="#dbe3e8", lw=0.9)
    for i, model in enumerate(MODELS):
        for key, delta, color, marker in [
            ("conflict", 0.18, "#a4390e", "o"),
            ("agreement", -0.18, "#005881", "s"),
        ]:
            v, lo, hi = effects[model, f"{key}_any_flip"]
            y = 2 - i + delta
            ax.errorbar(
                v,
                y,
                xerr=[[v - lo], [hi - v]],
                fmt=marker,
                color=color,
                markersize=5.2,
                lw=1.8,
                capsize=3,
            )
            ax.text(107, y, key.title(), size=9, color=color, va="center")
            ax.text(
                155,
                y,
                f"{v:.1f}%",
                size=9.6,
                weight="bold",
                color=color,
                va="center",
                ha="right",
            )
    fig.text(
        0.025,
        0.066,
        "Forced YES/NO choices  •  768 groups per condition  •  95% intervals resample 64 families within strata",
        color=GREY,
        size=8.8,
    )
    if any(label.endswith("†") for label in labels.values()):
        fig.text(
            0.025,
            0.03,
            "†  Below the planned 80% accuracy threshold when both benchmarks agree. Few changes can reflect repeated errors.",
            color=INK,
            size=8.6,
        )
    out.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(out / "layout.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "layout.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("effects", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    plot(args.effects, args.out)
