"""Plan a one-sided upper limit on a future panel advantage. No new observations."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write
from review_resources import GRID, LABELS, MAX_CASES, PILOT, STUDY, TOKENS
from scipy.special import betaincinv
from scipy.stats import binom

FREQ_ERROR = 0.01
WINS_ERROR = 0.04
GOAL = 0.8


def upper(successes, n, alpha):
    """One-sided binomial upper limit, including the no-trials case."""
    x, m = np.broadcast_arrays(np.asarray(successes), np.asarray(n))
    if (
        not 0 < alpha < 1
        or (x < 0).any()
        or (x > m).any()
        or (m % 1).any()
        or (x % 1).any()
    ):
        raise ValueError("Invalid counts or level")
    return np.where(x == m, 1.0, betaincinv(x + 1, np.maximum(1, m - x), 1 - alpha))


def margin_limit(n, m, w):
    return upper(m, n, FREQ_ERROR) * np.maximum(0, 2 * upper(w, m, WINS_ERROR) - 1)


def critical(n, m, tau):
    """Largest number of panel wins that still excludes an advantage of tau."""
    if not 0 < tau <= 1:
        raise ValueError("Invalid margin")
    q = upper(m, n, FREQ_ERROR)
    p = np.minimum(1, (1 + tau / q) / 2)
    # U_w < p iff the binomial lower tail at p is strictly below alpha.
    k = binom.ppf(WINS_ERROR, m, p).astype(int) - 1
    k = np.where(q < tau, m, k)
    if (margin_limit(n, m, np.maximum(0, k))[k >= 0] >= tau).any():
        raise ArithmeticError("Cutoff does not reject")
    if (margin_limit(n, m, np.minimum(m, k + 1))[k < m] < tau).any():
        raise ArithmeticError("Missed a rejecting count")
    return k


def probability(n, q, tau, delta=0.0, *, full=False):
    """Probability of ruling out an advantage >= tau when the actual gain is delta.

    For the fast grid calculation include a central range of M. Omitted
    probability is bounded and the returned power is a lower bound up to
    floating-point error. Use the full sum for reported sample sizes.
    """
    if not isinstance(n, int) or n < 1 or not 0 < q <= 1 or not -q <= delta <= q:
        raise ValueError("Invalid paired design")
    lo, hi = 0, n
    if not full:
        lo = int(binom.ppf(1e-12, n, q))
        hi = int(binom.isf(1e-12, n, q))
    m = np.arange(lo, hi + 1)
    k = critical(n, m, tau)
    prob = binom.pmf(m, n, q)
    if abs(prob.sum() - 1) > 1e-10:
        raise ArithmeticError("Missing tail mass")
    return float(prob @ binom.cdf(k, m, (1 + delta / q) / 2))


def required(q, tau):
    previous = 0
    for n in range(GRID, MAX_CASES + 1, GRID):
        current = probability(n, q, tau)
        if abs(current - GOAL) < 1e-9:
            current = probability(n, q, tau, full=True)
        if current >= GOAL:
            power = probability(n, q, tau, full=True)
            if n > GRID:
                previous = probability(n - GRID, q, tau, full=True)
            if not previous < GOAL <= power:
                raise ArithmeticError("Check grid")
            return n, previous, power
    raise ValueError("Increase the planning grid")


def estimates():
    r = read(STUDY / "results/summary.csv")[0]
    example = (float(r["fixes_pct"]) + float(r["harms_pct"])) / 100
    for q in (0.03, example, 0.10, 0.20):
        for tau in (0.01, 0.005):
            n, prev, p = required(q, tau)
            size = probability(n, q, tau, tau, full=True)
            if size > FREQ_ERROR + WINS_ERROR:
                raise ArithmeticError("Oversize test")
            pairs = 5 * (n + PILOT)
            yield {
                "scenario": "stanford_mean" if q == example else "illustrative",
                "disagreement": q,
                "margin_pp": 100 * tau,
                "assumed_true_gap_pp": 0,
                "freq_alpha": FREQ_ERROR,
                "conditional_alpha": WINS_ERROR,
                "grid": GRID,
                "evaluation_cases": n,
                "previous_grid_power": prev,
                "power": p,
                "false_exclusion_at_margin": size,
                "pilot_labels": LABELS,
                "expected_eval_labels": n * q,
                "p95_eval_labels": int(binom.ppf(0.95, n, q)),
                "expected_hours_two_ratings_2min_each": (LABELS + n * q) * 4 / 60,
                "all_five_pair_judgments": pairs,
                "tokens_per_judgment": TOKENS,
                "device_hours_at_1500_tokens_s": pairs * TOKENS / 1500 / 3600,
                "device_hours_at_10000_tokens_s": pairs * TOKENS / 10000 / 3600,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_csv", type=Path)
    a = parser.parse_args()
    if a.new_csv.exists():
        parser.error("Supply a new path")
    write(a.new_csv, estimates())
