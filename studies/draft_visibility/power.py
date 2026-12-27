"""Planning only. Correlated writer screens, paired changes, source variance and cost stops."""

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

from .design import (
    BET,
    LARGE,
    MIN_EACH_DIRECTION,
    MIN_SOURCES,
    PER_SCREEN,
    PER_SPLIT,
    TIERS,
    USD,
    Plan,
    cost_parts,
    expectation,
)

SEED = 731203
RUNS = 20_000
# Two writer split probabilities and correctness discordance *conditional* on split.
# Probability of using the same trigger uniform and probability of sharing the change.
SCENARIOS = {
    "optimistic": (0.12, 0.18, 0.04, 0.4, 0.35),
    "rare": (0.01, 0.03, 0.08, 0.4, 0.35),
    "central": (0.06, 0.14, 0.15, 0.4, 0.35),
    "archive_like": (0.0794, 0.2837, 0.292, 0.4, 0.35),
    "high_dependence": (0.10, 0.10, 0.15, 0.9, 0.9),
}
LENGTHS = {
    "short": (600, 256, 80),
    "central": (1200, 512, 160),
    "long": (2400, 1024, 320),
    "output_cap": (1200, 2048, 160),
}
# 0 no split, 1 split no change, 2 correction, 3 loss.
PAIR = np.array(list(itertools.product(range(4), repeat=2)))
T = (PAIR != 0).sum(axis=1)
X = np.array([0, 0, 1, -1])[PAIR].sum(axis=1)


def joint(p, r, mix):
    return mix * min(p, r) + (1 - mix) * p * r


def probabilities(params, scale, delta):
    p, r, q, link, rho = params
    p, r = p * scale, r * scale
    both = joint(p, r, link)
    z = np.array([1 - q, (q + delta) / 2, (q - delta) / 2])
    a = np.zeros((4, 4))
    a[0, 0] = 1 - p - r + both
    a[1:, 0] = (p - both) * z
    a[0, 1:] = (r - both) * z
    a[1:, 1:] = both * ((1 - rho) * np.outer(z, z) + rho * np.diag(z))
    assert np.all(a >= 0) and abs(a.sum() - 1) < 1e-10
    return a.ravel()


def eligible(sources, plus, minus):
    return (sources >= MIN_SOURCES) & (plus >= MIN_EACH_DIRECTION) & (minus >= MIN_EACH_DIRECTION)


def contrast(counts, conditional):
    """Delta method for equal format sizes, paired writers, ratio of sums."""
    n = counts.sum(-1)
    assert np.all(n == n[0, 0]) and n[0, 0] > 1
    denominator = T if conditional else np.full_like(T, 2)
    numerator = counts @ X
    opportunities = counts @ denominator
    den = opportunities.sum(1)
    est = numerator.sum(1) / np.maximum(den, 1)
    residual = X[None, :] - est[:, None] * denominator
    ss = (counts * residual[:, None, :] ** 2).sum(-1)
    ss -= (numerator - est[:, None] * opportunities) ** 2 / n
    se = np.sqrt(np.maximum(0, (ss * n / (n - 1)).sum(1))) / np.maximum(den, 1)
    return est, se


def rates(plan, params, delta, rng, draws=RUNS):
    by_domain, extra = [], 0
    for scale in (0.8, 1.2):
        probs = probabilities(params, scale, delta)
        group = rng.multinomial(plan.controls // 2, probs, size=draws)
        extra = extra + group @ T
        other = rng.multinomial((plan.sources - plan.controls) // 2, probs, size=draws)
        by_domain.append(group + other)
    counts = np.stack(by_domain, axis=1)
    all_counts = counts.sum(1)
    splits = all_counts @ T
    yes = eligible(all_counts @ (T > 0), all_counts @ (X > 0), all_counts @ (X < 0))
    est, se = contrast(counts, True)
    full, se_full = contrast(counts, False)
    within = yes & (abs(est) + norm.ppf(0.95) * se < PER_SPLIT)
    both = within & (abs(full) + norm.ppf(0.95) * se_full < PER_SCREEN)
    superiority = all_counts @ np.log1p(BET * X) >= np.log(40)
    exclude_large = all_counts @ np.log1p(BET * (LARGE * T - X)) >= np.log(20)
    harm = all_counts @ np.log1p(-BET * X) >= np.log(40)
    out = {}
    for name, length in LENGTHS.items():
        part = cost_parts(*length)
        cost = (
            part["technical"]
            + plan.sources * part["source"]
            + splits * part["split"]
            + extra * part["component_extra"]
        ) / USD
        # $0.20 planning buffer exceeds any single reservation at this tariff.
        funded = cost + 0.20 <= plan.cap
        out[name] = {
            "complete": float(np.mean(funded)),
            "p95_usd": float(np.quantile(cost, 0.95)),
            "eligible_funded": float((yes & funded).mean()),
            "equivalent_funded": float((within & funded).mean()),
            "both_correct_funded": float((both & funded).mean()),
            "exclude_large_funded": float((exclude_large & funded).mean()),
            "harm_funded": float((harm & funded).mean()),
            "superior_funded": float((superiority & funded).mean()),
        }
    return dict(
        delta=delta,
        adequate_events=float(yes.mean()),
        equivalent=float(within.mean()),
        both_correct=float(both.mean()),
        exclude_large=float(exclude_large.mean()),
        superior=float(superiority.mean()),
        lengths=out,
    )


def planning(plan, params):
    p, r, q, link, rho = params
    joint_rate = np.mean([joint(p * s, r * s, link) for s in (0.8, 1.2)])
    deff = 1 + 2 * rho * joint_rate / (p + r)
    se = math.sqrt(q * deff / ((p + r) * plan.sources))
    target = (norm.ppf(0.95) + norm.ppf(0.9)) ** 2 * q * deff
    designs = {}
    for name, margin in [
        ("conditional", PER_SPLIT),
        ("both_correct", min(PER_SPLIT, 2 * PER_SCREEN / (p + r))),
    ]:
        splits = target / margin**2
        n = 8 * math.ceil(splits / (p + r) / 8)
        designs[name] = dict(
            min_splits=math.ceil(splits),
            sources=n,
            usd=expectation(Plan(n, n // 4, 0, "power only"), (p + r) / 2)["usd"],
        )
    return dict(
        design_effect=deff,
        half90=norm.ppf(0.95) * se,
        mde80=(norm.ppf(0.975) + norm.ppf(0.8)) * se,
        targets=designs,
    )


def simulate(draws=RUNS):
    rng = np.random.default_rng(SEED)
    output = {"seed": SEED, "draws": draws, "scenarios": SCENARIOS, "lengths": LENGTHS, "tiers": {}}
    for key, plan in TIERS.items():
        per_tier = output["tiers"][key] = {}
        for scenario, params in SCENARIOS.items():
            rate = sum(params[:2]) / 2
            per_tier[scenario] = dict(
                design=planning(plan, params),
                resources={k: expectation(plan, rate, *v) for k, v in LENGTHS.items()},
                tests=[
                    rates(plan, params, d, rng, draws)
                    for d in (0.0, PER_SPLIT, min(LARGE, params[2]))
                ],
            )
    return output


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.write_text(json.dumps(simulate(), indent=2, allow_nan=False) + "\n")
