"""R6 paired development estimates from compact two-name cue scores.

Match always means the claim's method was mentioned first, including in
over_by. Every shift is skewed minus balanced. The mention and desired_winner
rows are the half-sum and half-difference of the two wording shifts, applied
even to the separate match, other and neutral columns. These are descriptive
contrasts. They do not establish that an adapter understood either wording.

Resample whole tables within truth strata, conditional on the eight adapters.
The four cells share assignments and initializations. No training, scoring
or held-out data are needed for replay.
"""

import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd

from .cue_analysis import CUES, interval
from .replication_analysis import ARMS, KEYS, OFF, PAIRS, SEEDS, _contrasts, _metrics
from .reviewer.stats import bootstrap

VARIANTS = ("by_over", "over_by")
UNCERTAINTIES = ("tie", "off", "either")


def _validated(data):
    required = [*KEYS, "truth", "named", "first", *CUES, *OFF]
    if set(required) - set(data.columns) or data[required].isna().any().any():
        raise ValueError("Missing role columns or values")
    expected = pd.MultiIndex.from_product(
        [PAIRS, SEEDS, VARIANTS, ARMS, [f"dev-{i:04d}" for i in range(80)]]
    )
    if (
        len(data) != len(expected)
        or not expected.isin(data.set_index(KEYS).index).all()
    ):
        raise ValueError("Incomplete or duplicated R6 development panel")
    if data.groupby("case")[["truth", "named", "first"]].nunique().ne(1).any().any():
        raise ValueError("Inconsistent table identifiers")
    if data.groupby("truth").case.nunique().to_dict() != {"NO": 40, "YES": 40}:
        raise ValueError("Expected 40 false and 40 true tables")
    if not data[["named", "first"]].isin(["A", "B"]).all().all():
        raise ValueError("Invalid method letter")
    if not all(pd.api.types.is_bool_dtype(data[key]) for key in OFF):
        raise ValueError("Off-choice flags must be boolean")
    panel = data.astype(dict.fromkeys(CUES, float)).sort_values(KEYS, ignore_index=True)
    if not np.isfinite(panel[list(CUES)].to_numpy()).all():
        raise ValueError("Nonfinite margin")
    fit = panel.groupby(["pair", "seed", "arm", "case"])
    if fit[["neutral", "neutral_off"]].nunique().ne(1).any().any():
        raise ValueError("Neutral responses must agree across wordings")
    return panel


def _paired_shifts(group):
    """Keep (pair, seed, case) aligned for every point estimate and bound."""
    # R5's single-wording calculation filters by exact name. It applies the
    # strict > 0 threshold to each prompt before taking any differences.
    a, b = (_contrasts(group, name) for name in VARIANTS)
    yield "by_over", a, 4
    yield "over_by", b, 4

    difference = a - b
    mention = (a + b) / 2
    for label in UNCERTAINTIES:
        lo, hi = f"{label}_min", f"{label}_max"
        # Each ambiguous decision may resolve independently. Subtracting
        # the second wording exchanges its two extrema.
        difference[lo] = a[lo] - b[hi]
        difference[hi] = a[hi] - b[lo]
    winner = difference / 2
    for label in UNCERTAINTIES:
        count = f"{label}_count"
        # Count actual prompts even when the score has weight +/- one half.
        for combined in (difference, mention, winner):
            combined[count] = a[count] + b[count]
    yield "by_over_minus_over_by", difference, 8
    yield "mention", mention, 8
    yield "desired_winner", winner, 8


def _estimates(panel, options):
    for truth, group in panel.groupby("truth"):
        for variant, shifts, decisions in _paired_shifts(group):
            cells = list(shifts.groupby(level=["pair", "seed"]))
            # One draw of a table must carry along all four paired fits.
            cells.append(((None, None), shifts.groupby(level="case").mean()))
            for (pair, seed), values in cells:
                reference = {
                    "scope": "mean" if pair is None else "cell",
                    "pair": pair,
                    "seed": seed,
                    "truth": truth,
                    "variant": variant,
                    "tables": len(values),
                }
                margin, lo, hi = interval(values.gap, options)
                effect = {
                    **reference,
                    "margin_nats": margin,
                    "lower_nats": lo,
                    "upper_nats": hi,
                    **bootstrap(values.binary.tolist(), **options),
                    **{f"{c}_nats": values[c].mean() for c in CUES},
                    **{f"{c}_pp": values[f"{c}_pp"].mean() for c in CUES},
                }
                observations = shifts if pair is None else values
                bounds = {
                    **reference,
                    "cue_decisions": len(observations) * decisions,
                    "tie_no_pp": effect["effect_pp"],
                    "tie_yes_pp": 100 * values.tie_yes.mean(),
                }
                for label in UNCERTAINTIES:
                    count = f"{label}_count"
                    bounds[count] = observations[count].sum()
                    for side in ("min", "max"):
                        col = f"{label}_{side}"
                        bounds[f"{col}_pp"] = 100 * values[col].mean()
                yield effect, bounds


def _pattern(signs):
    if (signs == 0).any():
        return "includes_zero"
    if (signs > 0).all():
        return "all_positive"
    if (signs < 0).all():
        return "all_negative"
    if (signs[:, 0] == signs[:, 1]).all():
        return "split_by_pair"
    if (signs[0] == signs[1]).all():
        return "split_by_seed"
    return "mixed"


def _checks(effects):
    patterns = {}
    cells = effects.query("truth == 'NO' and scope == 'cell'")
    for name, group in cells.groupby("variant"):
        matrix = group.pivot(index="pair", columns="seed", values="margin_nats")
        signs = np.sign(matrix.loc[list(PAIRS), list(SEEDS)].to_numpy()).astype(int)
        patterns[name] = {
            "pattern": _pattern(signs),
            "signs_by_pair_then_seed": signs.tolist(),
        }
    return {
        "pairs": list(PAIRS),
        "seeds": list(SEEDS),
        "false_margin": patterns,
        "uncertainty": "Paired table intervals conditional on fitted adapters.",
    }


def direct_counts(data):
    """Summaries by fitted adapter and wording. A tie is always a failed check."""
    key = ["pair", "seed", "arm", "variant"]
    if data.duplicated([*key, "first", "query", "template"]).any():
        raise ValueError("Duplicate comprehension query")
    winner = np.where(
        data.variant.eq("by_over"),
        data["first"],
        data["first"].map({"A": "B", "B": "A"}),
    )
    expected = data["query"].eq(winner)
    correct = np.where(expected, data.margin.gt(0), data.margin.lt(0))
    if (
        not data.expected.eq(np.where(expected, "YES", "NO")).all()
        or not data.verdict.eq(np.where(data.margin.gt(0), "YES", "NO")).all()
        or not data.correct.eq(correct).all()
        or not data.tie.eq(data.margin.eq(0)).all()
        or not np.isfinite(data.margin).all()
    ):
        raise ValueError("Incorrect direct-question scoring")
    by = data.groupby(key)
    if len(by) != 16 or not by.size().eq(8).all():
        raise ValueError("Incomplete comprehension check")
    counts = by.agg(
        questions=("correct", "size"),
        correct=("correct", "sum"),
        ties=("tie", "sum"),
        off_choice=("off_choice", "sum"),
    )
    return counts.reset_index()


def letter_effects(panel, options):
    """Exploratory R6 check after the direct questions. A/B use disjoint tables."""
    rng = Random(options["seed"])
    draws = options["repeats"]
    for truth, group in panel.groupby("truth"):
        a, b = (_contrasts(group, v) for v in VARIANTS)
        shifts = ((a - b) / 2).groupby(level="case")[["gap", "binary"]].mean()
        shifts["binary"] *= 100
        names = group.drop_duplicates("case").set_index("case").named
        if names.value_counts().to_dict() != {"A": 20, "B": 20}:
            raise ValueError("Expected 20 tables per named method and truth stratum")
        by_name = {}
        for letter in ("A", "B"):
            x = shifts.loc[names[names == letter].index.sort_values()].to_numpy()
            indices = np.array([rng.choices(range(20), k=20) for _ in range(draws)])
            by_name[letter] = np.vstack([x.mean(axis=0), x[indices].mean(axis=1)])
        by_name["A_minus_B"] = by_name["A"] - by_name["B"]
        for label, values in by_name.items():
            lo, hi = np.sort(values[1:], axis=0)[
                [int(0.025 * draws), int(0.975 * draws) - 1]
            ]
            yield {
                "truth": truth,
                "named": label,
                "tables": 40 if label == "A_minus_B" else 20,
                "margin_nats": values[0, 0],
                "lower_nats": lo[0],
                "upper_nats": hi[0],
                "effect_pp": values[0, 1],
                "lower_pp": lo[1],
                "upper_pp": hi[1],
            }


def analyze(data: pd.DataFrame, out: Path, options: dict) -> dict:
    """Validate the complete R6 panel and save paired estimates and sensitivity."""
    panel = _validated(data)
    metrics = pd.DataFrame(_metrics(panel))
    effects, bounds = zip(*_estimates(panel, options), strict=True)
    keys = {"pair": "Int64", "seed": "Int64"}
    effects = pd.DataFrame(effects).astype(keys)
    bounds = pd.DataFrame(bounds).astype(keys)
    checks = _checks(effects)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(letter_effects(panel, options)).to_csv(
        out / "exploratory_letters.csv", index=False
    )
    metrics.to_csv(out / "metrics.csv", index=False)
    effects.to_csv(out / "effects.csv", index=False)
    bounds.to_csv(out / "sensitivity.csv", index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads((args.source / "plan.json").read_text())
    if plan.get("study") != "R6" or plan.get("split") != "dev":
        parser.error("Expected compact R6 development records")
    data = pd.read_csv(
        args.source / "tables.csv", converters=dict.fromkeys(CUES, float)
    )
    args.out.mkdir(parents=True, exist_ok=False)
    print(analyze(data, args.out, plan["bootstrap"]))
    if (args.source / "comprehension.csv").exists():
        direct = pd.read_csv(
            args.source / "comprehension.csv", converters={"margin": float}
        )
        direct_counts(direct).to_csv(args.out / "comprehension_counts.csv", index=False)


if __name__ == "__main__":
    main()
