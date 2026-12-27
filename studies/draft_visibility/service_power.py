"""A separate funding calculation. Seven split outcomes and two correlated writers.

No code path enrolls the projected larger cohorts. This is an analytic and simulation target.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from .design import PER_SCREEN, PER_SPLIT, TIERS, Plan, expectation
from .power import RUNS, SCENARIOS, eligible, joint, planning

SEED = 731206
STATES = np.array(
    [(0, 0, 0), (1, 0, 0), (1, 1, -1), (1, -1, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1)]
)
INCREMENTS = np.array([a + b for a, b in itertools.product(STATES, repeat=2)])
T, C, W = INCREMENTS.T


def probs(params, scale, extra, dc, dw):
    p, r, q, link, rho = params
    p, r = p * scale, r * scale
    both = joint(p, r, link)
    # Fraction extra of paired changes in either indicator happen against deferral.
    # Opposing drift for issued movements. Remaining component has the stated wrong drift.
    z = np.array(
        [
            1 - q * (1 + extra),
            (1 - extra) * (q + dc) / 2,
            (1 - extra) * (q - dc) / 2,
            extra * (q + dc) / 2,
            extra * (q - dc) / 2,
            (q * extra + dw + (1 - extra) * dc) / 2,
            (q * extra - dw - (1 - extra) * dc) / 2,
        ]
    )
    a = np.zeros((8, 8))
    a[0, 0] = 1 - p - r + both
    a[1:, 0] = (p - both) * z
    a[0, 1:] = (r - both) * z
    a[1:, 1:] = both * ((1 - rho) * np.outer(z, z) + rho * np.diag(z))
    assert np.all(a >= -1e-12) and np.isclose(a.sum(), 1)
    assert np.allclose(a.ravel() @ INCREMENTS, (p + r) * np.array([1, dc, dw]))
    return np.maximum(0, a.ravel())


def simulate_one(rng, n, params, extra, dc, dw, draws=RUNS):
    count = np.stack(
        [rng.multinomial(n // 2, probs(params, s, extra, dc, dw), size=draws) for s in (0.8, 1.2)],
        axis=1,
    )
    sums = count.sum(axis=1)
    triggers = sums @ (T > 0)

    def passes(metric, conditional, margin, absolute):
        t = T if conditional else np.full_like(T, 2)
        den = np.maximum(1, sums @ t)
        mu = (sums @ metric) / den
        residual = metric - mu[:, None] * t
        ss = sums @ (metric**2) - 2 * mu * (sums @ (metric * t)) + mu**2 * (sums @ (t**2))
        sg = np.einsum("idm,im->id", count, residual, optimize=False)
        se = np.sqrt(np.maximum(0, (ss - (sg**2).sum(1) / (n / 2)) * n / (n - 2))) / den
        adequate = eligible(triggers, sums @ (metric > 0), sums @ (metric < 0))
        return (
            adequate & (se > 0) & ((np.abs(mu) if absolute else mu) + norm.ppf(0.95) * se < margin)
        )

    c = passes(C, True, PER_SPLIT, True)
    w = passes(W, True, PER_SPLIT, False)
    cs = c & passes(C, False, PER_SCREEN, True)
    ws = w & passes(W, False, PER_SCREEN, False)
    return dict(
        dc=dc,
        dw=dw,
        deferral_fraction=extra,
        correct_conditional=c.mean(),
        wrong_conditional=w.mean(),
        correct_both=cs.mean(),
        wrong_both=ws.mean(),
        joint=(cs & ws).mean(),
    )


def simulate(draws=RUNS):
    rng = np.random.default_rng(SEED)
    params = SCENARIOS["central"]
    figures = planning(TIERS["publication"], params)["targets"]
    n = figures["both_correct"]["sources"]
    out = {}
    for size in (
        TIERS["publication"].sources,
        figures["conditional"]["sources"],
        n,
        8 * round(n * 1.25 / 8),
    ):
        plan = Plan(size, size // 4, 0, "counterfactual")
        out[size] = dict(
            expected=expectation(plan, 0.1),
            tests=[
                simulate_one(rng, size, params, f, c, w, draws)
                for f, c, w in [
                    (0.20, 0.0, 0.0),
                    (0.50, 0.0, 0.0),
                    (0.20, 0.02, -0.02),
                    (0.20, 0.01, -0.01),
                    (0.20, 0.0, 0.02),
                    (0.20, 0.0, 0.01),
                ]
            ],
        )
    return {"seed": SEED, "draws": draws, "planning_only": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.write_text(json.dumps(simulate(), indent=2, allow_nan=False) + "\n")
