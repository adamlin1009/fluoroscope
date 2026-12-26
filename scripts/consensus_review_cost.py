"""Post-result review load for existing PandaLM comparators, with paired refits."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from consensus_check import source
from consensus_data import PANELS, complete, disputed, load, write
from consensus_study import (
    METHODS,
    REPS,
    SEEDS,
    audit_rows,
    contrast,
    labels,
    quantities,
    resamples,
    totals,
)

from fluoroscope.consensus import events, global_weights
from fluoroscope.order_assignment import switch_cells

COMPARISONS = (
    ("cancel", "independent"),
    ("cancel", "shared"),
    ("shared", "independent"),
    ("cancel", "selected"),
)
METRICS = (
    "answered_pp",
    "majority_pp",
    "extra_reviews_per_1000",
    "avoided_wrong_per_1000",
    "risk_pp",
    "avoided_wrong_equalized_per_1000",
)


def contrasts(weights, scores):
    """Differences in reviews required, agreement and mistakes avoided."""
    decisions = weights @ scores
    vs = [
        contrast(decisions[:, [METHODS.index(i), METHODS.index(j)]])
        for i, j in COMPARISONS
    ]
    out = np.stack(vs) * [100, 100, -1000, -1, 100, -1]
    # The counting identity is restricted to complete cases of three judges.
    # With the same resampled questions and policies, direct changes add.
    # Thinning uses a different common rate in each contrast.
    np.testing.assert_allclose(
        out[0, :, :5], out[1, :, :5] + out[2, :, :5], atol=1e-9, rtol=0
    )
    full = out[:3, 0]
    if not np.allclose(full[:, 2], 10 * full[:, 1] + 2 * full[:, 3], rtol=0, atol=1e-8):
        raise ArithmeticError("Wrong review accounting")
    return out


def components(x, y, group, weights):
    """Account for review and agreement changes on the complete subset."""
    active, index, candidate, oppose = switch_cells(x)
    stable = (x[:, :, 0] == x[:, :, 1]).sum(axis=1)
    always_right = candidate == y
    masks = {
        "none": stable == 0,
        **{f"only_{j + 1}": active & (index == j) for j in range(3)},
        "two": stable == 2,
        "all": stable == 3,
    }
    rows = events(x, y)
    for rule, base in COMPARISONS[:3]:
        diff = weights[METHODS.index(rule)] - weights[METHODS.index(base)]
        effect = (diff @ rows)[:, 1:] * [0.5, -0.5, -0.5]
        # Only opposition of two switchers can change expected majority.
        d = oppose @ diff[:4]
        predicted = d * (always_right.astype(float) - 0.5)
        np.testing.assert_allclose(predicted, effect[:, 0], rtol=0, atol=1e-10)
        if not np.allclose(effect[stable >= 2], 0, rtol=0, atol=1e-10):
            raise ArithmeticError("Inert ballot changed")
        for block, mask in {"total": np.ones(len(x), bool), **masks}.items():
            m, r, w = effect[mask].sum(axis=0)
            yield {
                "policy": rule,
                "comparator": base,
                "stable": block,
                "n": int(mask.sum()),
                "questions": len(set(group[mask])),
                "sole_stable_correct": int(np.sum(active & always_right & mask)),
                "majority_correct_change": m,
                "extra_reviews": r,
                "avoided_wrong": w,
                "questions_changing_majority": len(
                    set(group[mask & (abs(effect[:, 0]) > 1e-10)])
                ),
                "questions_changing_wrong": len(
                    set(group[mask & (abs(effect[:, 2]) > 1e-10)])
                ),
            }


def patterns(records):
    """Classify the two displayed slots directly from the raw reply recount."""
    counts = Counter()
    for pilot, valid, _, ref, choices in records:
        if pilot or not valid or ref not in ("model_a", "model_b"):
            continue
        labels = []
        for a, b in choices:
            if a == b:
                labels.append("right" if a == ref else "wrong")
            else:
                # The original order places model_a first. A changed candidate
                # means the displayed slot stayed the same after reversal.
                labels.append("A" if a == "model_a" else "B")
        if sum(s in ("A", "B") for s in labels) == 2:
            counts[tuple(labels)] += 1
    return [
        {"first": i, "second": j, "third": k, "n": v}
        for (i, j, k), v in sorted(counts.items())
    ]


def review(cache, out):
    board = load(cache)
    p = board.pilot
    y = labels(cache, np.ones(len(p), bool))
    stored = json.loads((out / "fit.json").read_text())
    results = []
    contrib = []
    slots = []
    for name, names in PANELS.items():
        x = board.subset(names)
        pilot = x[p]
        fixed = np.array([stored[name]["weights"][k] for k in METHODS])
        use = disputed(pilot)
        np.testing.assert_allclose(
            fixed[3:], global_weights(pilot[use]), rtol=0, atol=1e-12
        )
        keep = ~p & (y < 2) & complete(x)
        contrib.extend(
            {"panel": name, **r}
            for r in components(x[keep], y[keep], board.groups[keep], fixed)
        )
        parsed = patterns(source(cache, names))
        if sum(s["n"] for s in parsed) != int(switch_cells(x[keep])[0].sum()):
            raise ArithmeticError("Raw stable count differs from parsed count")
        slots.extend({"panel": name, **s} for s in parsed)
        assess = totals(x[~p], y[~p])
        point = contrasts(fixed, quantities(assess.sum(0)))
        draws = resamples(
            SEEDS[name],
            board.groups[p],
            use,
            audit_rows(pilot, y[p]),
            board.groups[~p],
            assess,
        )
        samples = np.stack(
            [
                contrasts(np.vstack([fit, global_weights(pilot[ids])]), scores)
                for ids, fit, scores in draws
            ]
        )
        for i, (rule, base) in enumerate(COMPARISONS):
            for j, subset in enumerate(("complete", "operational")):
                for k, metric in enumerate(METRICS):
                    # A selected single has no unanimity rule.
                    if base == "selected" and k >= 2:
                        continue
                    values = samples[:, i, j, k]
                    valid = values[np.isfinite(values)]
                    low, high = np.percentile(valid, [2.5, 97.5])
                    results.append(
                        {
                            "panel": name,
                            "subset": subset,
                            "policy": rule,
                            "comparator": base,
                            "metric": metric,
                            "point": point[i, j, k],
                            "resamples": len(valid),
                            "failed": REPS - len(valid),
                            "low": low,
                            "high": high,
                        }
                    )
    write(out / "review_cost.csv", results)
    write(out / "contributions.csv", contrib)
    write(out / "slots.csv", slots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    review(args.cache, args.out)
