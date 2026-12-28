"""Conditional EA2 shadow proposal. Deterministic sizing and price arithmetic only."""

import argparse
import itertools
import math
from functools import lru_cache

import numpy as np
from scipy.stats import beta, binom

from .exact import cutoff
from .run import RESULTS, save, verify_aggregate

DEST = RESULTS / "prospective"
N = 32_000
SCREEN = 1_000
CAP = 0.05
TARGET = 0.010
ALPHA = 0.025
ACTIVE_ALPHA = 0.0005
TAIL = ALPHA - ACTIVE_ALPHA
RATE = 0.000553 + 4 * 0.0000131 + 32 * 0.00000222
SECONDS_HOUR = 3600
TOKENS = 1536 + 32
RESERVES = (1160, 35800)


def interval(k, m, n):
    """97.5% task interval for the ternary score with Δ=2 E sign."""
    if not 0 <= k <= m <= n or n <= 0:
        raise ValueError("invalid signs")

    def exact(x, j, a):
        return (
            0 if not x else beta.ppf(a / 2, x, j - x + 1),
            1 if x == j else beta.isf(a / 2, x + 1, j - x),
        )

    q = exact(m, n, ACTIVE_ALPHA)
    p = exact(k, m, TAIL)
    r = np.clip(2 * np.outer(q, 2 * np.array(p) - 1), -1.0, 1.0)
    return float(r.min()), float(r.max())


@lru_cache(maxsize=8)
def boundaries(n, alpha=TAIL):
    return cutoff(np.arange(n + 1), alpha)


def operating(n, delta, q, scale=2.0, alpha=TAIL):
    """iid integration over active counts. Skipped probability below 3e-13."""
    if not 0 <= q <= 1 or abs(delta) > scale * q + 1e-12:
        raise ValueError("unsupported sign population")
    if not q:
        return 0.0, 0.0, 1.0
    lo, hi = binom.ppf([1e-13, 1 - 1e-13], n, q).astype(int)
    m = np.arange(lo, hi + 1)
    k = boundaries(n, alpha)[m]
    w = binom.pmf(m, n, q)
    if abs(w.sum() - 1) > 1e-9:
        raise ArithmeticError("missing mass")
    p = 0.5 + abs(delta) / (2 * scale * q)
    a = w @ binom.sf(k - 1, m, p)
    b = w @ binom.cdf(m - k, m, p)
    if delta == 0:
        b += a
        a = 0.0
    return a, b, max(0.0, 1 - a - b)


def lower(n=N, target=TARGET, ceiling=CAP, bins=128):
    """Power certificate across every compatible activity through ceiling.

    For each subrange bound M by binomial stochastic order and p from below.
    Minimize conditional success over the discrete m-range to handle sawteeth.
    """
    lo = target / 2
    if not 0 < lo <= ceiling <= 1:
        raise ValueError("incompatible activity cap")
    cut = boundaries(n)
    grid = np.linspace(lo, ceiling, bins + 1)
    for i, (left, right) in enumerate(itertools.pairwise(grid)):
        a = int(binom.ppf(0.001, n, left))
        b = int(binom.isf(0.001, n, right))
        m = np.arange(a, b + 1)
        if (
            binom.cdf(a - 1, n, left) > 0.0010000001
            or binom.sf(b, n, right) > 0.0010000001
        ):
            raise ArithmeticError("discrete tail")
        p = 0.5 + target / (4 * right)
        s = binom.sf(cut[m] - 1, m, p)
        j = int(np.argmin(s))
        yield {
            "bin": i,
            "low": left,
            "high": right,
            "p_min": p,
            "min_m": a,
            "max_m": b,
            "worst_m": int(m[j]),
            "worst_success": s[j],
            "guarantee": 0.998 * s[j],
        }


def screen():
    # One-sided 99% exact Clopper-Pearson screen. Excluded from confirmation.
    obs = np.arange(SCREEN)
    limit = beta.isf(0.01, obs + 1, SCREEN - obs)
    k = int(obs[limit <= CAP].max())
    return k, limit[k]


def futility():
    """Allow the .05 design law through unless there is evidence against it."""
    k = int(binom.ppf(0.99, SCREEN, CAP))
    return k, beta.ppf(0.01, k + 1, SCREEN - k)


def recruitment(power_floor):
    """Union bound. No independence needed between the two task families."""
    for rule, maximum, sizes in [
        ("rejected_positive_screen", screen()[0], (1120, 35600)),
        ("futility", futility()[0], RESERVES),
    ]:
        for attrition in (0, 0.05, 0.08, 0.10, 0.11, 0.15):
            a, b = [
                binom.cdf(n - 1, limit, 1 - attrition)
                for n, limit in zip((SCREEN, N), sizes, strict=True)
            ]
            miss = binom.sf(maximum, SCREEN, CAP)
            fail = miss + a + b + 1 - power_floor
            yield {
                "rule": rule,
                "attrition": attrition,
                "screen_limit": sizes[0],
                "confirmation_limit": sizes[1],
                "short_screen": a,
                "short_confirmation": b,
                "gate_fail_at_cap": miss,
                "task_lower": max(0, 1 - fail),
                "both_lower": max(0, 1 - 2 * fail),
            }


def power():
    k, limit = screen()
    f, first_fail = futility()
    for q in (
        0.0,
        0.0025,
        0.005,
        0.01,
        0.02,
        0.03,
        0.04,
        0.05,
        0.06,
        0.10,
        0.20,
        0.4,
        0.75,
        1.0,
    ):
        for d in (-0.020, -0.010, -0.005, 0, 0.005, 0.010, 0.020):
            if abs(d) > 2 * q + 1e-12:
                continue
            ok, bad, none = operating(N, d, q)
            yield {
                "n": N,
                "target": d,
                "activity": q,
                "rejected_max": k,
                "rejected_upper99": limit,
                "rejected_pass": binom.cdf(k, SCREEN, q),
                "max_screen_active": f,
                "lower99_first_fail": first_fail,
                "pilot_pass": binom.cdf(f, SCREEN, q),
                "pilot_and_correct": binom.cdf(f, SCREEN, q) * ok,
                "rejected_and_correct": binom.cdf(k, SCREEN, q) * ok,
                "correct": ok,
                "wrong": bad,
                "inconclusive": none,
            }


def costing():
    """Portions are cumulative only after both stage gates. Upper ceilings USD."""
    for name, n, extra, enroll, allocated in [
        ("screen", SCREEN, 2, RESERVES[0], 40),
        ("confirmation", N, 0, RESERVES[1], 560),
    ]:
        for task in ("machine", "human"):
            calls = n * (6 + extra)
            count = calls * TOKENS
            for speed in (500, 1000, 2000):
                time_s = count / speed
                hours = enroll * 0.25 if task == "human" else 0.0
                yield {
                    "stage": name,
                    "task": task,
                    "eligible": n,
                    "screened_limit": enroll,
                    "max_lost": enroll - n,
                    "calls": calls,
                    "assigned_calls": 3 * n,
                    "tokens_ceiling": count,
                    "tokens_s": speed,
                    "gpu_hours": time_s / SECONDS_HOUR,
                    "compute": time_s * RATE,
                    "compute_limit": allocated,
                    "annotation_hours": hours,
                    "annotation_limit": hours * 45,
                }


def allowance(n):
    """Dense iid sign rule with no activity assumption. Separate horizon."""
    ok, bad, none = operating(n, 0.01, 1.0, 4 / 3, ALPHA)
    return {"n": n, "correct": ok, "wrong": bad, "inconclusive": none}


def applicability():
    """Activity and signed support diagnostic only. Not a fresh pilot."""
    from .bank import OUT, public
    from .exact import activity
    from .planning import development

    sources = list(development()) + [
        public(t, r) for r in ("turnover", "composition") for t in OUT
    ]
    for b in sources:
        q = float(activity(b, "lean").mean())
        f = abs(b.change()).mean()
        yield {
            "task": b.task,
            "roster": b.roster,
            "inputs": b.n,
            "activity": q,
            "within_cap": q <= CAP,
            "nonzero": f,
            "supports_shift": f >= TARGET,
            "illustrative_screen": binom.cdf(futility()[0], SCREEN, q),
            "compatible": q <= CAP and f >= TARGET,
        }


def planning():
    rows = list(lower())
    v = min(r["guarantee"] for r in rows)
    if not v > 0.90 or not math.isfinite(v):
        raise ArithmeticError("power gate")
    return {
        "screen": list(power()),
        "applicability": list(applicability()),
        "recruitment": list(recruitment(v)),
        "envelope": rows,
        "spending": list(costing()),
        "unrestricted": [allowance(n) for n in (140000, 225000)],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--aggregates", action="store_true")
    args = p.parse_args()
    if args.aggregates:
        verify_aggregate(DEST)
    else:
        save(planning(), DEST, args.check)
