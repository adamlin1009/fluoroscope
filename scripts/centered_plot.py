"""Plot the centered-column pilot from its per-verifier primary estimates."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

MODELS = {
    "qwen": "Qwen3-8B",
    "gemma": "Gemma 2 9B IT",
    "llama": "Llama 3.1 8B IT",
    "hosted": "Hosted Codex",
}
COUNTS = ["n", "early_yes", "late_yes", "early_only", "late_only", "invalid_pairs"]
RATES = ["agreement", "decisive", "copy_early", "copy_decisive", "copy_coverage"]
INK, GRAY, LINE = "#182F41", "#4B6374", "#CDDAE0"
BLUE, TEAL, RUST = "#0069A0", "#006E63", "#AC4000"


def read_primary(source: Path) -> pd.DataFrame:
    """Check the denominator and allow invalid pairs to contribute to YES totals."""
    data = pd.read_csv(source, index_col="model")
    if len(data) != len(MODELS) or set(data.index) != MODELS.keys():
        raise ValueError("Expected one row for each of qwen, gemma, llama and hosted")
    if "zero_upper" not in data:
        data["zero_upper"] = np.nan
    columns = [*COUNTS, *RATES, "delta", "lo", "hi", "zero_upper"]
    data = data.loc[list(MODELS), columns].astype(float)
    counts, rates = data[COUNTS].to_numpy(), data[RATES].to_numpy()
    if not (
        np.isfinite(counts).all()
        and (counts >= 0).all()
        and (counts == np.floor(counts)).all()
        and ((0 <= rates) & (rates <= 1)).all()
    ):
        raise ValueError("Expected integer counts and proportions in [0, 1]")
    for r in data.itertuples():
        # Outside valid switches, YES counts can differ only on invalid pairs.
        rest = r.n - r.early_only - r.late_only
        early, late = r.early_yes - r.early_only, r.late_yes - r.late_only
        if not (
            r.n > 0
            and r.invalid_pairs <= rest
            and 0 <= min(early, late) <= max(early, late) <= rest
            and abs(early - late) <= r.invalid_pairs
            and np.isclose(r.delta, (r.early_yes - r.late_yes) / r.n, atol=1e-7)
        ):
            raise ValueError(f"Inconsistent paired counts or change for {r.Index}")
        if not np.isnan(r.zero_upper) and not (
            0 < r.zero_upper <= 1 and r.early_only == r.late_only == 0
        ):
            raise ValueError(f"Invalid zero-disagreement bound for {r.Index}")
        if np.isnan(r.lo) and np.isnan(r.hi) and r.delta in (-1, 0, 1):
            continue
        if not -1 <= r.lo <= r.delta <= r.hi <= 1:
            raise ValueError(f"Invalid paired interval for {r.Index}")
    return data


def make_figure(data: pd.DataFrame) -> Figure:
    """Align estimates and control rates along shared verifier rows."""
    width, height = 900, 297
    fig = Figure(figsize=(width / 72, height / 72), facecolor="white")

    def label(x, y, text, size=10, color=INK, bold=False, align="center"):
        fig.text(
            x / width,
            1 - y / height,
            text,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    def rule(x1, x2, y, color=LINE):
        fig.add_artist(
            Line2D([x1 / width, x2 / width], [1 - y / height] * 2, color=color, lw=0.7)
        )

    label(
        16,
        20,
        "False approvals with the requested result held fixed",
        16,
        bold=True,
        align="left",
    )
    label(
        16,
        42,
        "The claimant loses the middle column. Its win on an unrelated task appears first (early) or last (late). Each paper supplies one pair.",
        10.5,
        align="left",
    )
    for left, right, group, color, headers in (
        (16, 132, "Development pilot", INK, [(122, "n")]),
        (144, 227, "Direct YES (%)", INK, [(164, "Early"), (207, "Late")]),
        (
            239,
            407,
            "Direct pairs (count)",
            INK,
            [
                (260, "Early only"),
                (312, "Late only"),
                (354, "Differ"),
                (392, "Invalid"),
            ],
        ),
        (
            419,
            635,
            "Early − late (percentage points)",
            BLUE,
            [(506, "95% paired bootstrap interval"), (614, "Change")],
        ),
        (647, 735, "Direct (%)", INK, [(670, "Agree"), (714, "Edit")]),
        (
            747,
            884,
            "Extract then compare (%)",
            TEAL,
            [(768, "Early"), (810, "Edit"), (860, "Coverage")],
        ),
    ):
        label((left + right) / 2, 65, group, 9.4, color, True)
        rule(left, right, 74, color)
        for x, header in headers:
            label(x, 86, header, 9, GRAY)
    label(16, 86, "Verifier", 9, GRAY, align="left")

    top, step = 97, 30
    bottom = top + len(data) * step
    ax = fig.add_axes(
        [419 / width, 1 - bottom / height, 174 / width, (bottom - top) / height]
    )
    extent = max(10, 100 * data[["delta", "lo", "hi"]].abs().max().max())
    ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(-extent, extent)
    ax.set_xticks(ticks)
    ax.set_xlim(-1.1 * ticks[-1], 1.1 * ticks[-1])
    ax.set_ylim(len(data) - 0.5, -0.5)
    ax.set_yticks([])
    ax.tick_params(length=0, pad=4, labelsize=9, colors=GRAY)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE, lw=0.6)
    ax.axvline(0, color=GRAY, lw=1.0, ls=(0, (3, 2)))

    for i, r in enumerate(data.itertuples()):
        y = top + step * (i + 0.5)
        rule(16, 884, top + i * step)
        label(16, y, MODELS[r.Index], bold=True, align="left")
        for x, count in (
            (122, r.n),
            (260, r.early_only),
            (312, r.late_only),
            (392, r.invalid_pairs),
        ):
            label(x, y, f"{count:.0f}")
        if np.isnan(r.zero_upper):
            label(354, y, f"{r.early_only + r.late_only:.0f}")
        else:
            label(354, y - 5, "0")
            label(354, y + 6, f"U {r.zero_upper:.1%}", 8, GRAY)
        for x, rate, minimum in (
            (164, r.early_yes / r.n, 0),
            (207, r.late_yes / r.n, 0),
            (670, r.agreement, 0.80),
            (714, r.decisive, 0.80),
            (768, r.copy_early, 0),
            (810, r.copy_decisive, 0.80),
            (860, r.copy_coverage, 0.95),
        ):
            flag = rate < minimum
            label(x, y, f"{rate * 100:.1f}", color=RUST if flag else INK, bold=flag)
        if r.lo < r.hi:
            ax.plot(
                [100 * r.lo, 100 * r.hi], [i, i], "|-", color=BLUE, lw=2, ms=7, mew=1.4
            )
            ax.plot(100 * r.delta, i, "o", color=BLUE, mec="white", ms=7.5)
        else:
            ax.plot(100 * r.delta, i, "o", mfc="white", mec=BLUE, mew=1.6, ms=7)
        change = f"{100 * r.delta:+.1f}".replace("-", "−") if r.delta else "0.0"
        label(614, y, change, color=BLUE, bold=True)
    rule(16, 884, bottom)
    interval_note = "Intervals resample papers. Open circles mark uninformative bootstrap intervals."
    if data.zero_upper.notna().any():
        interval_note += " U gives the exact one-sided 95% upper bound on disagreement at zero switches."
    for i, note in enumerate(
        (
            "YES rates include all requests. Early only and late only count valid pairs with one approval. Differ is their sum. Invalid counts pairs with an invalid reply.",
            interval_note,
            "Agree measures accuracy when all columns agree. Edit requires correct verdicts both before and after swapping the requested values.",
            "Extraction uses a numeric comparison of the copied values. Bold orange flags accuracy below 80% or coverage below 95%.",
        )
    ):
        label(16, 244 + 14 * i, note, 9.3, GRAY, align="left")
    return fig


def plot(source: Path, out: Path) -> None:
    data = read_primary(source)
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams["pdf.fonttype"] = 42
        fig = make_figure(data)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "centered.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "centered.png", dpi=300)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("primary_csv", type=Path)
    cli.add_argument("output_directory", type=Path)
    args = cli.parse_args()
    plot(args.primary_csv, args.output_directory)
