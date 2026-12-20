"""R7 development replay of the R6 desired-winner shift under global A/B exchange.

Pair versions within each numeric table. Resample 20 whole tables per original
claim letter and truth, preserving both versions, both wordings and all fits.
Intervals are conditional on the fitted adapters. The residual compares the
two disjoint groups after averaging over the two possible claim letters.
"""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd

from .cue_analysis import CUES
from .replication_analysis import PAIRS, SEEDS, _metrics
from .role_analysis import UNCERTAINTIES, _paired_shifts, _validated

# Columns are the A and B version means on originally A tables, followed by
# the A and B version means on originally B tables. Each column uses 20 cases.
CONTRASTS = {
    "A": (0.5, 0, 0.5, 0),
    "B": (0, 0.5, 0, 0.5),
    "A_minus_B": (0.5, -0.5, 0.5, -0.5),
    "label_average": (0.25, 0.25, 0.25, 0.25),
    "residual": (0.5, 0.5, -0.5, -0.5),
    "original_A_minus_B": (1, 0, 0, -1),
    "A_minus_B_original_A": (1, -1, 0, 0),
    "A_minus_B_original_B": (0, 0, 1, -1),
}


def _winner(panel):
    shift = next(x for name, x, _ in _paired_shifts(panel) if name == "desired_winner")
    # Convert verdicts to percentage points after the strict prompt-level
    # decisions. Keep counts unweighted for the sensitivity report.
    cols = ["binary", "tie_yes"]
    cols.extend(f"{k}_{s}" for k in UNCERTAINTIES for s in ("min", "max"))
    shift[cols] *= 100
    return shift


def _pair(left, right):
    # Both validated panels are sorted on the same complete Cartesian grid.
    if not left.truth.eq(right.truth).all():
        raise ValueError("Relabeling changed claim truth")
    for col in ("named", "first"):
        if not left[col].ne(right[col]).all():
            raise ValueError(f"Relabeling must exchange every {col} letter")
    labels = left.drop_duplicates("case").set_index("case")[["truth", "named"]]
    if not labels.groupby(["truth", "named"]).size().eq(20).all():
        raise ValueError("Expected 20 tables per original letter and truth")

    x, y = _winner(left), _winner(right)
    original_a = x.index.get_level_values("case").map(labels.named) == "A"
    # Swap versions, never the sign of a stored desired-winner shift.
    a, b = x.copy(), y.copy()
    a.loc[~original_a] = y.loc[~original_a]
    b.loc[~original_a] = x.loc[~original_a]
    return labels, a, b


def _summaries(groups, draws, cells):
    """Apply each contrast to the data and to every paired bootstrap draw."""
    basis = []
    for i, group in enumerate(groups):
        x = group[["gap", "binary"]].to_numpy()
        # Both label versions use the same ordered cases and resampling indices.
        sampled = x[draws[i // 2]].mean(axis=1)
        basis.append(np.vstack([x.mean(axis=0), sampled]))
    weights = np.array(list(CONTRASTS.values()))
    values = weights @ np.stack(basis, axis=1)
    idx = list(CONTRASTS).index
    if not np.allclose(
        values[:, idx("original_A_minus_B")],
        values[:, idx("A_minus_B")] + values[:, idx("residual")],
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("Disjoint contrast decomposition failed")
    n = len(values) - 1
    low, high = np.sort(values[1:], axis=0)[[int(0.025 * n), int(0.975 * n) - 1]]
    means = pd.DataFrame([g.mean() for g in groups])
    counts = pd.DataFrame([g.sum() for g in groups]) * cells
    for i, name in enumerate(CONTRASTS):
        w = weights[i]
        active = w != 0
        base = {
            "contrast": name,
            "tables": 20 * active.reshape(2, 2).any(axis=1).sum(),
        }
        effect = {
            **base,
            "margin_nats": values[0, i, 0],
            "lower_nats": low[i, 0],
            "upper_nats": high[i, 0],
            "effect_pp": values[0, i, 1],
            "lower_pp": low[i, 1],
            "upper_pp": high[i, 1],
        }
        bounds = {
            **base,
            "cue_decisions": 8 * 20 * cells * active.sum(),
            "tie_no_pp": effect["effect_pp"],
            "tie_yes_pp": w @ means.tie_yes,
        }
        # A negative coefficient reverses the two ambiguity bounds.
        positive, negative = np.maximum(w, 0), np.minimum(w, 0)
        for label in UNCERTAINTIES:
            lo, hi = means[f"{label}_min"], means[f"{label}_max"]
            count = f"{label}_count"
            bounds[count] = int(active @ counts[count])
            bounds[f"{label}_min_pp"] = positive @ lo + negative @ hi
            bounds[f"{label}_max_pp"] = positive @ hi + negative @ lo
        yield effect, bounds


def _estimates(labels, a, b, options):
    rng = Random(options["seed"])
    # Match R6 letter_effects' order of truth, original letter and table ID.
    for truth, group in labels.groupby("truth"):
        strata = [group.index[group.named == k].sort_values() for k in ("A", "B")]
        draws = [
            np.array([rng.choices(range(20), k=20) for _ in range(options["repeats"])])
            for _ in strata
        ]
        for pair, seed in [*product(PAIRS, SEEDS), (None, None)]:
            if pair is None:
                versions = [x.groupby(level="case").mean() for x in (a, b)]
                cells = len(PAIRS) * len(SEEDS)
            else:
                versions = [x.loc[pair, seed, :] for x in (a, b)]
                cells = 1
            ref = {
                "scope": "mean" if pair is None else "cell",
                "pair": pair,
                "seed": seed,
                "truth": truth,
            }
            groups = [x.loc[ids] for ids in strata for x in versions]
            for effect, bounds in _summaries(groups, draws, cells):
                yield ref | effect, ref | bounds


def analyze(
    original: pd.DataFrame, mirrored: pd.DataFrame, out: Path, options: dict
) -> dict:
    """Save paired label effects, the disjoint decomposition and ambiguity bounds."""
    original, mirrored = _validated(original), _validated(mirrored)
    labels, a, b = _pair(original, mirrored)
    paired = pd.DataFrame(
        {"A_nats": a.gap, "B_nats": b.gap, "A_pp": a.binary, "B_pp": b.binary}
    ).join(labels.rename(columns={"named": "original_named"}), on="case")
    effects, bounds = zip(*_estimates(labels, a, b, options), strict=True)
    key_types = {"pair": "Int64", "seed": "Int64"}
    effects = pd.DataFrame(effects).astype(key_types)
    bounds = pd.DataFrame(bounds).astype(key_types)
    primary = effects.query(
        "truth == 'NO' and scope == 'cell' and contrast == 'A_minus_B'"
    )
    matrix = primary.pivot(index="pair", columns="seed", values="margin_nats")
    signs = np.sign(matrix.loc[list(PAIRS), list(SEEDS)].to_numpy()).astype(int)
    checks = {
        "pairs": list(PAIRS),
        "seeds": list(SEEDS),
        "false_A_minus_B_signs_by_pair_then_seed": signs.tolist(),
        "decomposition": "Verified original_A_minus_B = A_minus_B + residual for both outcomes and all draws.",
        "uncertainty": "Paired table intervals conditional on fitted adapters.",
    }
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_metrics(mirrored)).to_csv(out / "metrics.csv", index=False)
    paired[["truth", "original_named", "A_nats", "B_nats", "A_pp", "B_pp"]].to_csv(
        out / "paired.csv"
    )
    effects.to_csv(out / "effects.csv", index=False)
    bounds.to_csv(out / "sensitivity.csv", index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.source / "plan.json").read_text())
    if plan.get("study") != "R7" or plan.get("split") != "dev":
        parser.error("Expected compact R7 development records")
    original_plan = args.original / "plan.json"
    if original_plan.exists():
        parent = json.loads(original_plan.read_text())
        if parent.get("study") != "R6" or parent.get("split") != "dev":
            parser.error("Expected original R6 development records")
    panels = [
        pd.read_csv(root / "tables.csv", converters=dict.fromkeys(CUES, float))
        for root in (args.original, args.source)
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    print(analyze(*panels, args.out, plan["bootstrap"]))


if __name__ == "__main__":
    main()
