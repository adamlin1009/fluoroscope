"""Blind, illustrative design precision. Accept only sizes and unlabelled vote counts.

Every simulated source contributes once per writer. No outcomes, labels, costs,
candidate scores, resizing rule or choices about which effects to publish.
"""

from math import ceil, comb, sqrt
from numbers import Integral, Real
from statistics import NormalDist

import numpy as np

from .reference.six_draw import PUBLIC, SEED, WRITERS

REPS = 10_000
MOMENTS = (0.10, 0.35, 1.00)
SPLIT = np.array([1 - (comb(k, 3) + comb(6 - k, 3)) / 20 for k in range(7)])
Z80 = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)


def _histogram(values):
    a = np.asarray(values, dtype=object)
    if a.shape != (7,) or not all(isinstance(x, Real) and not isinstance(x, bool) for x in a):
        raise ValueError("Expected seven nonnegative frequencies per writer")
    h = a.astype(float)
    if not np.isfinite(h).all() or not np.isfinite(h.sum()) or h.min() < 0 or h.sum() <= 0:
        raise ValueError("Expected positive total mass and finite nonnegative frequencies")
    return h / h.sum()


def _law(freq, first):
    """Distribution of an input's trigger weight across a complete bank."""
    if first:
        p = float(freq @ SPLIT)
        return np.array([0.0, 1.0]), np.array([1 - p, p])
    values, ix = np.unique(SPLIT, return_inverse=True)
    return values, np.bincount(ix, weights=freq)


def _common_rank(x, y):
    """Couple sorted trigger weights by one uniform rank per source."""
    a, p = x
    b, q = y
    p_hi, q_hi = np.cumsum(p), np.cumsum(q)
    upper = np.minimum.outer(p_hi, q_hi)
    lower = np.maximum.outer(p_hi - p, q_hi - q)
    use = upper > lower
    weights = ((a[:, None] + b) / 2)[use]
    prob = (upper - lower)[use]
    return weights, prob / prob.sum()


def _simulate(law, moment, groups, rng):
    """Null signs are shared by all disputed starts within a source and writer."""
    t, p = law
    active = t > 0
    sign_mass = moment * p[active] / 2
    values = np.r_[t[active], -t[active], 0.0]
    probabilities = np.r_[sign_mass, sign_mass, max(0.0, 1 - 2 * sign_mass.sum())]
    probabilities /= probabilities.sum()
    sample = np.zeros(REPS)
    for n in groups.values():
        sample += (rng.multinomial(n, probabilities, size=REPS) @ values) / n
    source_variance = float(moment * ((t * t) @ p))
    return sample / len(groups), source_variance


def _summarize(simulated, variance, groups):
    lo, hi = np.percentile(simulated * 100, [2.5, 97.5], method="linear")
    se = 100 * sqrt(variance * sum(1 / n for n in groups.values())) / len(groups)
    return {
        "source_second_moment": variance,
        "analytic_se_pp": se,
        "analytic_se_by_task_pp": {c: 100 * sqrt(variance / n) for c, n in groups.items()},
        "simulated_se_pp": float(simulated.std(ddof=1) * 100),
        "simulated_null_middle95_pp": [float(lo), float(hi)],
        "normal_80pct_design_pp": Z80 * se if variance > 0 else None,
    }


def _scenario(frequencies, groups, rng):
    report = {"writers": {}}
    for m, f in frequencies.items():
        report["writers"][m] = {
            "normalized_frequencies": f.tolist(),
            "mean_split_pct": float(100 * (f @ SPLIT)),
            "expected_groups_any_split": float(sum(groups.values()) * f[1:6].sum()),
        }
    for mode in ("all20", "first3"):
        x, y = (_law(frequencies[m], mode == "first3") for m in WRITERS)
        shared = _common_rank(x, y)
        report[mode] = {}
        for v in MOMENTS:
            a, va = _simulate(x, v, groups, rng)
            b, vb = _simulate(y, v, groups, rng)
            together, joint = _simulate(shared, v, groups, rng)
            report[mode][f"{v:.2f}"] = {
                "qwen": _summarize(a, va, groups),
                "olmo": _summarize(b, vb, groups),
                "equal_independent": _summarize((a + b) / 2, (va + vb) / 4, groups),
                "equal_common_rank_and_sign": _summarize(together, joint, groups),
            }
    return report


def project(sizes, triggers):
    """Return a JSON-safe design illustration. No data access or fitting.

    sizes[corpus] is a count of sources. triggers[writer][k] is the frequency
    of k YES verdicts in six complete technical draws, for k = 0,...,6.
    Frequencies may be counts or proportions. The private pilot supplies no labels.
    """
    if not isinstance(sizes, dict) or set(sizes) - {*PUBLIC, "stints"}:
        raise ValueError("Unknown corpus in design sizes")
    if not all(
        isinstance(n, Integral) and not isinstance(n, bool) and n >= 0 for n in sizes.values()
    ):
        raise ValueError("Expected nonnegative integer source counts")
    groups = {c: int(sizes[c]) for c in PUBLIC if sizes.get(c, 0) > 0}
    if not groups:
        raise ValueError("At least one published corpus is required")
    if not isinstance(triggers, dict) or set(triggers) != set(WRITERS):
        raise ValueError("Need one histogram for each of the two fixed writers")
    scenarios = {
        "technical": {m: _histogram(triggers[m]) for m in WRITERS},
        "invented_sparse": {m: _histogram([4, 1, 0, 0, 0, 1, 4]) for m in WRITERS},
        "invented_max_split": {m: _histogram([0, 0, 0, 1, 0, 0, 0]) for m in WRITERS},
    }
    rng = np.random.default_rng(SEED)
    return {
        "seed": SEED,
        "null_draws": REPS,
        "published_groups": groups,
        "five_task_layout": len(groups) == 5,
        "split_probability_by_yes_count": SPLIT.tolist(),
        "independent_dispute_illustration": {
            "conditional_gain_pp": 5.0,
            "second_moment": 0.35,
            "normal_80pct_count": ceil(Z80**2 * 0.35 / 0.05**2),
        },
        "scenarios": {k: _scenario(v, groups, rng) for k, v in scenarios.items()},
        "scope": "Blind null simulations under stipulated moments. No resizing or power guarantee.",
    }
