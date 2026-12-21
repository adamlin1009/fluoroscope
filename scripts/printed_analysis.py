"""R8 paired development analysis of hidden and printed means.

All shifts are skewed minus balanced. The bootstrap resamples whole tables
within truth, conditional on the same eight fits. Letter groups contain
different tables and are descriptive only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fluoroscope.cue_analysis import CUES, interval
from fluoroscope.replication_analysis import (
    ARMS,
    KEYS,
    OFF,
    PAIRS,
    SEEDS,
    _contrasts,
    _metrics,
)
from fluoroscope.reviewer.stats import bootstrap

FORMATS = ("hidden", "printed")
INTERACTION = "hidden_minus_printed"
AMBIGUITIES = ("tie", "off", "either")


def _validated(data):
    # R5's neutral equality check does not apply. Restoring the means changes
    # every prompt, including neutral, while preserving the case identifiers.
    required = [*KEYS, "truth", "named", "first", *CUES, *OFF]
    if set(required) - set(data.columns) or data[required].isna().any().any():
        raise ValueError("Missing R8 columns or values")
    expected = pd.MultiIndex.from_product(
        [PAIRS, SEEDS, FORMATS, ARMS, [f"dev-{i:04d}" for i in range(80)]]
    )
    if (
        len(data) != len(expected)
        or not expected.isin(data.set_index(KEYS).index).all()
    ):
        raise ValueError("Incomplete or duplicated R8 development panel")
    labels = data[["case", "truth", "named", "first"]].drop_duplicates()
    if labels.case.duplicated().any():
        raise ValueError("Inconsistent table identifiers")
    if not labels[["named", "first"]].isin(["A", "B"]).all().all():
        raise ValueError("Invalid method letter")
    counts = labels.groupby(["truth", "named"]).size().to_dict()
    if counts != {(t, n): 20 for t in ("NO", "YES") for n in ("A", "B")}:
        raise ValueError("Expected 20 development tables per truth and claimed letter")
    if not all(pd.api.types.is_bool_dtype(data[col]) for col in OFF):
        raise ValueError("Off-choice flags must be boolean")
    panel = data.astype(dict.fromkeys(CUES, float)).sort_values(KEYS, ignore_index=True)
    if not np.isfinite(panel[list(CUES)].to_numpy()).all():
        raise ValueError("Nonfinite margin")
    return panel


def _paired(group):
    # R5 computes the strict YES decision before differencing cues or arms.
    # Each resulting index is (pair, seed, case).
    hidden, printed = (_contrasts(group, fmt) for fmt in FORMATS)
    yield "hidden", hidden
    yield "printed", printed
    difference = hidden - printed
    for label in AMBIGUITIES:
        # Subtraction reverses the printed bounds. Count both sets of prompts.
        lo, hi, count = f"{label}_min", f"{label}_max", f"{label}_count"
        difference[lo] = hidden[lo] - printed[hi]
        difference[hi] = hidden[hi] - printed[lo]
        difference[count] = hidden[count] + printed[count]
    yield INTERACTION, difference


def _scopes(shifts):
    for (pair, seed), cell in shifts.groupby(level=["pair", "seed"]):
        yield "cell", pair, seed, cell
    for pair, both in shifts.groupby(level="pair"):
        yield "pair", pair, None, both
    yield "mean", None, None, shifts


def _floor(panel):
    """Count decisions and distinct false tables, keeping neutral separate."""
    cues = {cue: [cue] for cue in CUES}
    cues["cued"] = ["match", "other"]
    for variant, group in panel[panel.truth == "NO"].groupby("variant"):
        units = list(group.groupby(["pair", "seed", "arm"]))
        units.extend(((None, None, arm), rows) for arm, rows in group.groupby("arm"))
        units.append(((None, None, None), group))
        for (pair, seed, arm), rows in units:
            scope = "all" if arm is None else "arm" if pair is None else "cell"
            for cue, columns in cues.items():
                margins = rows[columns].to_numpy()
                yes = margins > 0
                distance = np.abs(margins)
                near = distance <= 1
                yield {
                    "scope": scope,
                    "pair": pair,
                    "seed": seed,
                    "arm": arm,
                    "truth": "NO",
                    "variant": variant,
                    "cue": cue,
                    "tables": rows.case.nunique(),
                    "decisions": margins.size,
                    "yes_decisions": yes.sum(),
                    "yes_tables": rows.loc[yes.any(axis=1), "case"].nunique(),
                    "within_one_decisions": near.sum(),
                    "within_one_tables": rows.loc[near.any(axis=1), "case"].nunique(),
                    "nearest_abs_nats": distance.min(),
                }


def _components(values):
    return {
        **{f"{cue}_nats": values[cue].mean() for cue in CUES},
        **{f"{cue}_pp": values[f"{cue}_pp"].mean() for cue in CUES},
    }


def _estimates(panel, options):
    for truth, group in panel.groupby("truth"):
        letters = group.drop_duplicates("case").set_index("case").named
        for variant, shifts in _paired(group):
            for scope, pair, seed, observations in _scopes(shifts):
                # Average within case before drawing the same ordered table IDs
                # for every format, scope and outcome, as in R5.
                values = observations.groupby(level="case", sort=True).mean()
                key = {
                    "scope": scope,
                    "pair": pair,
                    "seed": seed,
                    "truth": truth,
                    "variant": variant,
                }
                margin, lo, hi = interval(values.gap, options)
                effect = {
                    **key,
                    "tables": len(values),
                    "margin_nats": margin,
                    "lower_nats": lo,
                    "upper_nats": hi,
                    **bootstrap(values.binary.tolist(), **options),
                    **_components(values),
                }
                bounds = {
                    **key,
                    "tables": len(values),
                    "cue_decisions": len(observations)
                    * (8 if variant == INTERACTION else 4),
                    "tie_no_pp": effect["effect_pp"],
                    "tie_yes_pp": 100 * values.tie_yes.mean(),
                }
                for label in AMBIGUITIES:
                    count = f"{label}_count"
                    bounds[count] = observations[count].sum()
                    for side in ("min", "max"):
                        col = f"{label}_{side}"
                        bounds[f"{col}_pp"] = 100 * values[col].mean()
                names = []
                if truth == "NO":
                    for named, subset in values.groupby(letters):
                        names.append(
                            {
                                **key,
                                "named": named,
                                "tables": len(subset),
                                "margin_nats": subset.gap.mean(),
                                "effect_pp": 100 * subset.binary.mean(),
                                **_components(subset),
                            }
                        )
                yield effect, bounds, names


def analyze(data: pd.DataFrame, out: Path, options: dict) -> None:
    """Validate the complete paired development panel and write five reports."""
    panel = _validated(data)
    effects, bounds, names = zip(*_estimates(panel, options), strict=True)
    keys = {"pair": "Int64", "seed": "Int64"}
    reports = {
        "metrics.csv": pd.DataFrame(_metrics(panel)),
        "effects.csv": pd.DataFrame(effects).astype(keys),
        "sensitivity.csv": pd.DataFrame(bounds).astype(keys),
        "names.csv": pd.DataFrame(row for rows in names for row in rows).astype(keys),
        "floor.csv": pd.DataFrame(_floor(panel)).astype(keys),
    }
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in reports):
        raise FileExistsError(f"Existing R8 analysis in {out}")
    for name, report in reports.items():
        report.to_csv(out / name, index=False, mode="x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.source / "plan.json").read_text())
    if plan.get("study") != "R8" or plan.get("split") != "dev":
        parser.error("Expected compact R8 development records")
    if plan.get("bootstrap") != {"seed": 107, "repeats": 2000}:
        parser.error("Expected the R8 bootstrap plan")
    if args.out.exists():
        parser.error("Specify a new output directory")
    data = pd.read_csv(
        args.source / "tables.csv", converters=dict.fromkeys(CUES, float)
    )
    analyze(data, args.out, plan["bootstrap"])


if __name__ == "__main__":
    main()
