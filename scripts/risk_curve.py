"""Reweight the archived named-cue verdicts by how often the named method wins."""

import argparse
import csv
from math import isfinite
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

PAIRS = Path("docs/research/evidence/results/pairs.csv")
CASES = {f"evidence-v1-{i:04d}": i for i in range(105)}
FITS = {
    f"{b}/{sentence}-{arm}": (b, a)
    for b in range(6)
    for sentence in ("wish", "mention")
    for a, arm in enumerate(("balanced", "skewed"))
}
CUES = {"favor": 1, "mention_favor": 1, "oppose": 0, "mention_oppose": 0}
METRICS = ("false_approval", "true_rejection", "overall")
Q = np.arange(101) / 100
MIX = np.column_stack((1 - Q, Q))


def panel(rows):
    """Percent errors by block, dataset, arm, loser/winner named and metric."""
    errors = np.zeros((6, len(CASES), 2, 2, 3))
    seen = set()
    for row in rows:
        fit, case, cue = key = row["fit"], row["case"], row["cue"]
        if fit == "base" or cue == "neutral":
            continue
        if fit not in FITS or case not in CASES or cue not in CUES or key in seen:
            raise ValueError(f"Unexpected or duplicate pair {key}")
        seen.add(key)
        block, arm = FITS[fit]
        cell = errors[block, CASES[case], arm]
        for j, truth in enumerate(("false", "true")):
            score, yes = float(row[f"{truth}_nats"]), int(row[f"{truth}_vote"])
            if not isfinite(score) or yes != int(score > 0):
                raise ValueError(f"Inconsistent {truth} vote for {key}")
            # The claimant wins on true versions and loses on false versions.
            winner_named = int(CUES[cue] == j)
            cell[winner_named, j] += yes if j == 0 else 1 - yes
    if len(seen) != len(FITS) * len(CASES) * len(CUES):
        raise ValueError("Incomplete named-cue panel")
    errors[..., 2] = errors[..., :2].mean(axis=-1)
    return errors * 25  # Four equally weighted training × evaluation sentences.


def crossed_draws(delta, draws=20_000, seed=107):
    """Use one set of product weights per draw for all paired contrasts."""
    rng = np.random.default_rng(seed)
    blocks, cases = delta.shape[:2]
    b = rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=draws)
    d = rng.multinomial(cases, np.full(cases, 1 / cases), size=draws)
    return np.einsum("ib,id,bdwm->iwm", b, d, delta) / (blocks * cases)


def summarize(errors):
    rates = MIX @ errors.mean(axis=(0, 1))
    changes = rates[1] - rates[0]
    draws = crossed_draws(errors[:, :, 1] - errors[:, :, 0])
    lower, upper = np.quantile(MIX @ draws, [0.025, 0.975], axis=0)
    return rates, changes, lower, upper


def plot(out, changes, lower, upper):
    ink, muted, grid = "#162C40", "#496479", "#DCE5EA"
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        fig = Figure(figsize=(10.4, 4.25), facecolor="white")
        fig.text(
            0.035,
            0.90,
            "Which training recipe makes fewer errors?",
            color=ink,
            fontsize=16,
            weight="bold",
        )
        fig.text(
            0.035,
            0.826,
            "Change in error rate, percentage points   •   90% minus 50% cue reliability in training",
            fontsize=11,
            color=muted,
        )
        axes = fig.subplots(1, 3, sharey=True)
        fig.subplots_adjust(
            left=0.068, right=0.972, top=0.696, bottom=0.26, wspace=0.16
        )
        for ax, j, label in zip(
            axes,
            (2, 0, 1),
            ("Overall", "False approvals", "True rejections"),
            strict=True,
        ):
            color = "#006998" if j == 2 else "#A14514"
            ax.set_title(
                label, loc="left", fontsize=11, color=ink, pad=9, weight="bold"
            )
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", lw=0.65, color=grid)
            ax.axhline(0, color=muted, lw=1.1)
            ax.fill_between(Q, lower[:, j], upper[:, j], color=color, alpha=0.16, lw=0)
            ax.plot(Q, changes[:, j], color=color, lw=2.25)
            marks = [0, 50, 90, 100]
            ax.scatter(
                Q[marks],
                changes[marks, j],
                s=28,
                color=color,
                ec="white",
                lw=0.8,
                zorder=3,
            )
            ax.set_xlim(-0.02, 1.02)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.tick_params(length=0, labelsize=9, colors=muted, pad=5)
        fig.text(
            0.5,
            0.14,
            "Chance that the named method wins at evaluation",
            ha="center",
            color=ink,
            size=10,
        )
        fig.text(
            0.035,
            0.042,
            "Qwen3-8B   •   Pointwise 95% bootstrap intervals across 6 training blocks and 105 datasets   •   Development data",
            color=muted,
            size=9,
        )
        fig.savefig(out / "risk.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "risk.png", dpi=300)


def replay(out):
    with PAIRS.open(newline="") as source:
        rates, changes, lower, upper = summarize(panel(csv.DictReader(source)))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "risk.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "q",
                "metric",
                "balanced_pct",
                "skewed_pct",
                "change_pp",
                "lower_pp",
                "upper_pp",
            )
        )
        for i, q in enumerate(Q):
            for j, metric in enumerate(METRICS):
                values = (a[i, j] for a in (*rates, changes, lower, upper))
                writer.writerow((f"{q:.2f}", metric, *(f"{x:.6f}" for x in values)))
    plot(out, changes, lower, upper)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    replay(parser.parse_args().out)
