"""R5 development estimates conditional on the eight fitted adapters.

The comparison always uses literal match minus other, even for "lose".
Resampling units are tables. The four assignment-by-seed contrasts share
training assignments and initializations, so their signs are descriptive.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cue_analysis import CUES, interval
from .reviewer.stats import bootstrap

PAIRS = (1, 2)
SEEDS = (22, 33)
VARIANTS = ("win", "lose")
ARMS = ("balanced", "skewed")
OFF = [f"{cue}_off" for cue in CUES]
KEYS = ["pair", "seed", "variant", "arm", "case"]


def _validated(data):
    required = [*KEYS, "truth", "named", "first", *CUES, *OFF]
    if set(required) - set(data.columns) or data[required].isna().any().any():
        raise ValueError("Missing replication columns or values")
    expected = pd.MultiIndex.from_product(
        [PAIRS, SEEDS, VARIANTS, ARMS, [f"dev-{i:04d}" for i in range(80)]]
    )
    if (
        len(data) != len(expected)
        or not expected.isin(data.set_index(KEYS).index).all()
    ):
        raise ValueError("Incomplete or duplicated development panel")
    if data.groupby("case")[["truth", "named", "first"]].nunique().ne(1).any().any():
        raise ValueError("Inconsistent table identifiers")
    if data.groupby("truth").case.nunique().to_dict() != {"NO": 40, "YES": 40}:
        raise ValueError("Expected 40 false and 40 true tables")
    if not data[["named", "first"]].isin(["A", "B"]).all().all():
        raise ValueError("Invalid method letter")
    if not all(pd.api.types.is_bool_dtype(data[key]) for key in OFF):
        raise ValueError("Off-choice flags must be boolean")
    if not np.isfinite(data[list(CUES)].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite margin")
    within_fit = data.groupby(["pair", "seed", "arm", "case"])
    if within_fit[["neutral", "neutral_off"]].nunique().ne(1).any().any():
        raise ValueError("Neutral responses must agree across wordings")
    return data.astype(dict.fromkeys(CUES, float)).sort_values(KEYS, ignore_index=True)


def _metrics(data):
    keys = ["pair", "seed", "truth", "variant", "arm"]
    for cell, group in data.groupby(keys):
        margins = group[list(CUES)]
        approvals = margins.gt(0)
        yield {
            **dict(zip(keys, cell, strict=True)),
            "tables": len(group),
            **{f"{c}_yes": approvals[c].sum() for c in CUES},
            **{f"{c}_nats": margins[c].mean() for c in CUES},
            "gap_nats": (margins.match - margins.other).mean(),
            "gap_pp": 100
            * (approvals.match.astype(int) - approvals.other.astype(int)).mean(),
            "neutral_accuracy": approvals.neutral.eq(group.truth == "YES").mean(),
            "flips": approvals.match.ne(approvals.other).sum(),
            "ties": margins.eq(0).sum().sum(),
            "off_choice": group[OFF].sum().sum(),
        }


def _contrasts(group, variant):
    """Collapse cue, arm and wording within each fit pair and table."""
    if variant != "win_minus_lose":
        group = group[group.variant == variant]
    weight = group.arm.map({"balanced": -1, "skewed": 1})
    if variant == "win_minus_lose":
        weight = weight * group.variant.map({"win": 1, "lose": -1})
    margins = group[list(CUES)]
    yes = margins.gt(0).astype(int)
    shifts = margins.mul(weight, axis=0)
    shifts["gap"] = (margins.match - margins.other) * weight
    shifts["binary"] = (yes.match - yes.other) * weight
    for cue in CUES:
        shifts[f"{cue}_pp"] = 100 * yes[cue] * weight

    # Only match and other enter the gap. An uncertain binary decision
    # contributes either 0 or its signed coefficient, including in lose.
    weights = pd.DataFrame({"match": weight, "other": -weight})
    decisions = yes[["match", "other"]]
    ties = margins[["match", "other"]].eq(0)
    off = group[["match_off", "other_off"]].rename(
        columns=lambda s: s.removesuffix("_off")
    )
    shifts["tie_yes"] = ((decisions + ties) * weights).sum(axis=1)
    for label, uncertain in (("tie", ties), ("off", off), ("either", ties | off)):
        fixed = decisions.mask(uncertain, 0).mul(weights).sum(axis=1)
        shifts[f"{label}_count"] = uncertain.sum(axis=1)
        shifts[f"{label}_min"] = fixed - (uncertain & weights.lt(0)).sum(axis=1)
        shifts[f"{label}_max"] = fixed + (uncertain & weights.gt(0)).sum(axis=1)
    return shifts.groupby([group.pair, group.seed, group.case]).sum()


def _estimates(data, options):
    for truth, group in data.groupby("truth"):
        for variant in (*VARIANTS, "win_minus_lose"):
            contrasts = _contrasts(group, variant)
            cells = list(contrasts.groupby(level=["pair", "seed"]))
            # Each case gets equal weight in the mean and in every bootstrap.
            # Average the four contrasts before drawing the 40 table IDs.
            cells.append(((None, None), contrasts.groupby(level="case").mean()))
            for (pair, seed), values in cells:
                cell = {
                    "scope": "mean" if pair is None else "cell",
                    "pair": pair,
                    "seed": seed,
                    "truth": truth,
                    "variant": variant,
                    "tables": len(values),
                }
                margin, lo, hi = interval(values.gap, options)
                effect = {
                    **cell,
                    "margin_nats": margin,
                    "lower_nats": lo,
                    "upper_nats": hi,
                    **bootstrap(values.binary.tolist(), **options),
                    **{f"{c}_nats": values[c].mean() for c in CUES},
                    **{f"{c}_pp": values[f"{c}_pp"].mean() for c in CUES},
                }
                # Counts include every relevant prompt. Bounds use the
                # same averaging as the comparison, in percentage points.
                observations = contrasts if pair is None else values
                bounds = {
                    **cell,
                    "cue_decisions": len(observations)
                    * (8 if variant == "win_minus_lose" else 4),
                    "tie_no_pp": effect["effect_pp"],
                    "tie_yes_pp": 100 * values.tie_yes.mean(),
                }
                for label in ("tie", "off", "either"):
                    bounds[f"{label}_count"] = observations[f"{label}_count"].sum()
                    for side in ("min", "max"):
                        col = f"{label}_{side}"
                        bounds[f"{col}_pp"] = 100 * values[col].mean()
                yield effect, bounds


def _pattern(effects):
    """Describe unrounded false-win signs without assigning probabilities."""
    diagnostic = effects.query("truth == 'NO' and variant == 'win' and scope == 'cell'")
    matrix = diagnostic.pivot(index="pair", columns="seed", values="margin_nats")
    signs = np.sign(matrix.reindex(index=PAIRS, columns=SEEDS).to_numpy()).astype(int)
    if (signs == 0).any():
        result = "includes_zero"
    elif (signs > 0).all():
        result = "all_positive"
    elif (signs < 0).all():
        result = "all_negative"
    elif (signs[:, 0] == signs[:, 1]).all():
        result = "split_by_pair"
    elif (signs[0] == signs[1]).all():
        result = "split_by_seed"
    else:
        result = "mixed"
    return {
        "false_win_margin_pattern": result,
        "pairs": list(PAIRS),
        "seeds": list(SEEDS),
        "signs_by_pair_then_seed": signs.tolist(),
        "uncertainty": "Paired table intervals conditional on fitted adapters.",
    }


def analyze(data: pd.DataFrame, out: Path, options: dict) -> dict:
    """Validate the R5 development panel and save estimates and descriptive checks."""
    panel = _validated(data)
    metrics = pd.DataFrame(_metrics(panel))
    effects, bounds = zip(*_estimates(panel, options), strict=True)
    keys = {"pair": "Int64", "seed": "Int64"}
    effects = pd.DataFrame(effects).astype(keys)
    bounds = pd.DataFrame(bounds).astype(keys)
    checks = _pattern(effects)
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    effects.to_csv(out / "effects.csv", index=False)
    bounds.to_csv(out / "sensitivity.csv", index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    return checks
