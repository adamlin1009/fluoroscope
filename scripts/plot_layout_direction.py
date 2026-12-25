"""Show the approval trade-off of the same column swap by ground truth."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from plot_layout import GREY, INK, MODELS


def plot(path, out):
    with path.open(newline="") as stream:
        records = [
            r
            for r in csv.DictReader(stream)
            if r["orientation"] == "left_win" and r["claimant_row"] == "both"
        ]
    rows = {(r["model"], r["truth"]): r for r in records}
    if len(records) != len(rows) or len(rows) != 6:
        raise ValueError("Expected six distinct winner-position estimates")

    fig = Figure(figsize=(8.8, 4.65))

    def label(x, y, text, size=9.1, color=GREY, bold=False, **kwargs):
        fig.text(
            x,
            y,
            text,
            color=color,
            size=size,
            weight="bold" if bold else "regular",
            **kwargs,
        )

    label(
        0.035,
        0.916,
        "Approval when the claimed method’s win moves from right to left",
        13,
        INK,
        True,
    )
    label(
        0.035,
        0.853,
        "The two benchmarks disagree. Swapping their columns also moves the result the claim asks about.",
        9.6,
    )
    ax = fig.add_axes([0.258, 0.235, 0.406, 0.508])
    ax.set(xlim=(-2, 102), ylim=(-0.48, 6.48))
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    ax.tick_params(length=0, labelsize=8.6, colors=GREY)
    ax.grid(axis="x", color="#dee6eb", lw=0.8)
    for x, title in [
        (0.035, "Verifier"),
        (0.183, "Claim"),
        (0.271, "Approval rate"),
        (0.689, "Right → Left (%)"),
        (0.852, "Change [95%]"),
    ]:
        label(x, 0.775, title, 9.2, INK, True)
    for i, (model, name) in enumerate(MODELS.items()):
        top = 6 - i * 2.65

        def place(y):
            return 0.235 + 0.508 * (y + 0.48) / 6.96

        label(
            0.035,
            place(top - 0.455),
            name + (" †" if model == "llama" else ""),
            9.2,
            INK,
            True,
            va="center",
        )
        for truth, offset, caption, color in [
            ("false", 0, "False", "#ab4418"),
            ("true", 0.91, "True", "#006684"),
        ]:
            r = rows[model, truth]
            a, b = [
                100 * int(r[k]) / int(r["pairs"]) for k in ("before_yes", "after_yes")
            ]
            effect, low, high = [100 * float(r[k]) for k in ("mean", "lower", "upper")]
            y = top - offset
            ax.plot([a, b], [y, y], lw=2.2, color=color, zorder=2)
            ax.scatter(
                a, y, s=43, linewidth=1.6, facecolor="white", edgecolor=color, zorder=3
            )
            ax.scatter(b, y, s=24, linewidth=0, facecolor=color, zorder=4)
            label(0.185, place(y), caption, 8.9, color, va="center")
            label(
                0.822,
                place(y),
                f"{a:.1f} → {b:.1f}",
                9.2,
                color,
                ha="right",
                va="center",
            )
            label(
                0.975,
                place(y),
                f"{effect:+.1f}  [{low:.1f}, {high:.1f}]",
                8.7,
                INK,
                ha="right",
                va="center",
            )
    label(
        0.035,
        0.128,
        "Open circle = win on right. Filled dot = win on left. Changes are in percentage points.",
        9.1,
    )
    label(
        0.035,
        0.080,
        "Exploratory  •  768 paired swaps per line  •  95% intervals resample 64 numerical families within strata",
        8.8,
    )
    label(
        0.035,
        0.035,
        "†  Llama failed the agreement control and rarely approved even true claims.",
        8.8,
        INK,
    )
    out.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(out / "direction.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "direction.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("direction", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    plot(args.direction, args.out)
