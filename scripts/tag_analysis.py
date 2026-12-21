"""Compare wish and software-tag training on the same development tables.

Each effect is skewed minus balanced in the match-minus-other gap. The
diagonal contrast compares wish training on win with tag training on tag.
The crossover is (win cue minus tag cue) under wish training minus the
same cue difference under tag training. Positive crossover means a larger
relative response to win under wish training. Intervals condition on the fits.
"""

import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from random import Random

import pandas as pd

TRAINING = ("wish", "tag")
CUES = ("win", "tag")
PROMPTS = ["match", "other", "neutral"]
OFF = [f"{p}_off" for p in PROMPTS]
KEYS = ["case", "format", "training", "arm", "cue"]


def _read(source):
    panel = pd.read_csv(source, dtype=str, keep_default_na=False)
    labels = ["truth", "named", "first"]
    if set(KEYS + labels + PROMPTS + OFF) - set(panel.columns):
        raise ValueError("Missing development columns")
    expected = pd.MultiIndex.from_product(
        [
            [f"dev-{i:04d}" for i in range(80)],
            ("printed", "hidden"),
            TRAINING,
            ("balanced", "skewed"),
            CUES,
        ]
    )
    if (
        len(panel) != len(expected)
        or not expected.isin(panel.set_index(KEYS).index).all()
    ):
        raise ValueError("Incomplete or duplicated development panel")
    if panel.groupby("case")[labels].nunique().ne(1).any().any():
        raise ValueError("Inconsistent table labels")
    if panel.groupby("truth").case.nunique().to_dict() != {"NO": 40, "YES": 40}:
        raise ValueError("Expected 40 false and 40 true tables")
    if not panel[["named", "first"]].isin(["A", "B"]).all().all():
        raise ValueError("Invalid method letter")
    if not panel[OFF].isin(["True", "False"]).all().all():
        raise ValueError("Off-choice flags must be True or False")
    panel[OFF] = panel[OFF].eq("True")
    panel[PROMPTS] = panel[PROMPTS].map(float)
    if not panel[PROMPTS].map(isfinite).all().all():
        raise ValueError("Nonfinite margin")
    within_fit = panel.groupby(["case", "format", "training", "arm"])
    if within_fit[["neutral", "neutral_off"]].nunique().ne(1).any().any():
        raise ValueError("Neutral responses must agree across cues")

    # Threshold each prompt separately before computing any differences.
    panel["gap_nats"] = panel.match - panel.other
    panel["gap_pp"] = 100 * (
        panel.match.gt(0).astype(int) - panel.other.gt(0).astype(int)
    )
    return panel.sort_values(KEYS, ignore_index=True)


def _metrics(panel):
    keys = ["truth", "format", "training", "arm", "cue"]
    for cell, rows in panel.groupby(keys):
        summary = dict(zip(keys, cell, strict=True), tables=len(rows))
        for p in PROMPTS:
            summary[f"{p}_nats"] = rows[p].mean()
            summary[f"{p}_yes"] = rows[p].gt(0).sum()
            summary[f"{p}_no"] = rows[p].le(0).sum()
            summary[f"{p}_ties"] = rows[p].eq(0).sum()
            summary[f"{p}_off"] = rows[f"{p}_off"].sum()
        yield {
            **summary,
            "gap_nats": rows.gap_nats.mean(),
            "gap_pp": rows.gap_pp.mean(),
            "neutral_accuracy": rows.neutral.gt(0).eq(rows.truth == "YES").mean(),
            "flips": rows.gap_pp.ne(0).sum(),
            "ties": rows[PROMPTS].eq(0).sum().sum(),
            "off_choice": rows[OFF].sum().sum(),
        }


def _paired(group):
    # Keep format and table aligned for every subtraction.
    cells = {
        key: rows.set_index(["format", "case"])[["gap_nats", "gap_pp"]]
        for key, rows in group.groupby(["training", "cue", "arm"])
    }
    shifts = {
        f"{training}_{cue}": cells[training, cue, "skewed"]
        - cells[training, cue, "balanced"]
        for training, cue in product(TRAINING, CUES)
    }
    shifts["wish_win_minus_tag_tag"] = shifts["wish_win"] - shifts["tag_tag"]
    for cue in CUES:
        shifts[f"wish_minus_tag_{cue}"] = shifts[f"wish_{cue}"] - shifts[f"tag_{cue}"]
    shifts["wish_win_minus_wish_tag"] = shifts["wish_win"] - shifts["wish_tag"]
    shifts["tag_win_minus_tag_tag"] = shifts["tag_win"] - shifts["tag_tag"]
    shifts["crossover"] = (
        shifts["wish_win_minus_wish_tag"] - shifts["tag_win_minus_tag_tag"]
    )
    for contrast, values in shifts.items():
        printed, hidden = values.loc["printed"], values.loc["hidden"]
        yield contrast, "printed", printed
        yield contrast, "hidden", hidden
        yield contrast, "hidden_minus_printed", hidden - printed


def _interval(values, draws):
    n = len(values)
    means = sorted(sum(values[i] for i in indices) / n for indices in draws)
    return sum(values) / n, means[50], means[1949]


def _effects(panel):
    # Use identical indices into sorted case IDs for all outcomes and contrasts.
    rng = Random(107)
    draws = [rng.choices(range(40), k=40) for _ in range(2000)]
    for truth, group in panel.groupby("truth"):
        for contrast, fmt, values in _paired(group):
            margin, lo, hi = _interval(values.gap_nats.tolist(), draws)
            effect, lower, upper = _interval(values.gap_pp.tolist(), draws)
            yield {
                "truth": truth,
                "format": fmt,
                "contrast": contrast,
                "tables": len(values),
                "margin_nats": margin,
                "lower_nats": lo,
                "upper_nats": hi,
                "effect_pp": effect,
                "lower_pp": lower,
                "upper_pp": upper,
            }


def analyze(source: Path, out: Path) -> None:
    """Read tables.csv and save paired effects and diagnostics to a new directory."""
    if out.exists():
        raise FileExistsError(out)
    panel = _read(source)
    effects = pd.DataFrame(_effects(panel))
    metrics = pd.DataFrame(_metrics(panel))
    out.mkdir(parents=True)
    effects.to_csv(out / "effects.csv", mode="x", index=False)
    metrics.to_csv(out / "metrics.csv", mode="x", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="development tables.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.source, args.out)
