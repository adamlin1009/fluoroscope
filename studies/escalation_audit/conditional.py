"""Exact alternative when the recorded signs are independently half-retained."""

from functools import lru_cache

import numpy as np
from scipy.stats import binom, hypergeom

from .comparators import paired_data


@lru_cache(maxsize=8192)
def threshold(m, eligible, conflicts, beta):
    """Smallest positive sign count rejecting at .025 one-sided, or m+1.

    Only observed count m, preobservable eligibility, conflict count and fixed
    confidence allowance can enter the comparator. No actual population T.
    """
    if not (0 <= m <= eligible and conflicts >= 0 and 0 <= beta < 0.025):
        raise ValueError("incompatible counts")
    if m == 0:
        return 1
    t = np.arange(m, eligible + 1)
    if beta:
        t = t[
            (binom.cdf(m, t, 0.5) >= beta / 2) & (binom.sf(m - 1, t, 0.5) >= beta / 2)
        ]
    if not len(t):
        return m + 1
    k = np.minimum(t, (t + conflicts) // 2)
    # A population with the same number of positives and fewer negatives
    # dominates in the upper tail. Remove only dominated adjacent counts.
    keep = np.r_[True, np.diff(k) > 0]
    t, k = t[keep], k[keep]
    lo, hi = 0, m + 1
    while hi > lo + 1:
        x = (hi + lo) // 2
        worst = float(hypergeom.sf(x - 1, t, k, m).max())
        if worst + beta < 0.025 - 1e-12:
            hi = x
        else:
            lo = x
    return hi


def conditional_choice(plus, minus, eligible, conflicts=0, beta=0.001):
    if min(plus, minus) < 0:
        raise ValueError("negative count")
    cutoff = threshold(plus + minus, eligible, conflicts, beta)
    return int(plus >= cutoff) - int(minus >= cutoff)


def evaluate(pos, neg, eligible, k, beta):
    """Scorer side, sum over all possible independent thinning counts."""
    if min(pos, neg) < 0 or pos + neg > eligible:
        raise ValueError("bad support")
    x = np.arange(pos + 1)[:, None]
    y = np.arange(neg + 1)[None, :]
    prob = binom.pmf(x, pos, 0.5) * binom.pmf(y, neg, 0.5)
    if abs(1 - prob.sum()) > 1e-10:
        raise ArithmeticError("count law")
    cut = np.array([threshold(m, eligible, k, beta) for m in range(pos + neg + 1)])[
        x + y
    ]
    rec = (x >= cut).astype(int) - (y >= cut)
    return float(prob[rec == 1].sum()), float(prob[rec == -1].sum())


def singleton(b):
    """Eligibility depends only on the chosen observation protocol, never the key."""
    if b.g == b.n:
        yield "common_finish", b.n, 0, b.change(b.shared_new)
    if b.roster == "archive":
        return
    if b.g == b.n:
        # Identical marginal score law for two four-arm designs and paired half.
        yield "paired_half_and_four_arm", b.n, 0, b.change()
    kind = paired_data(b)[2]
    eligible = np.isin(kind, (1, 2))
    if np.max(np.bincount(b.group[eligible]), initial=0) <= 1:
        yield (
            "live_bounds_all",
            int(eligible.sum()),
            int((kind == 3).sum()),
            b.change() * eligible,
        )


def recount(banks):
    for b in banks:
        for design, n, k, d in singleton(b):
            delta = (
                b.change(b.shared_new).mean()
                if design == "common_finish"
                else b.change().mean()
            )
            i, j = int((d > 0).sum()), int((d < 0).sum())
            for beta in (0, 0.001):
                a, z = evaluate(i, j, n, k, beta)
                yield {
                    "task": b.task,
                    "roster": b.roster,
                    "policy": design,
                    "beta": beta,
                    "inputs": b.n,
                    "eligible": n,
                    "k": k,
                    "true_plus": i,
                    "true_minus": j,
                    "delta": delta,
                    "correct": (delta > 0) * a + (delta < 0) * z,
                    "wrong": (delta <= 0) * a + (delta >= 0) * z,
                    "undecided": max(0, 1 - a - z),
                    "retain_old_regret": abs(delta) * (1 - z if delta < 0 else z),
                }
