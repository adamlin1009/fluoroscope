"""Planning examples only, for a single trained pair of binary decision policies."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write
from scipy.stats import binom

STUDY = Path("docs/research/local-information")
MAX_CASES = 80_000
GRID = 100
PILOT = 600
LABELS = 25
TOKENS = 2048
ALPHA = 0.05


def tails(maximum, alpha=ALPHA):
    """Largest lower-tail count with conditional null probability <= alpha/2."""
    if maximum < 0 or not 0 < alpha < 1:
        raise ValueError("Invalid test specification")
    m = np.arange(maximum + 1)
    k = binom.ppf(alpha / 2, m, 0.5).astype(np.int64)
    k -= binom.cdf(k, m, 0.5) > alpha / 2
    if (binom.cdf(k, m, 0.5) > alpha / 2).any() or (
        binom.cdf(k + 1, m, 0.5) <= alpha / 2
    ).any():
        raise ArithmeticError("Wrong conditional size")
    return k


def given_counts(k, q, difference):
    if not 0 < q <= 1 or abs(difference) > q:
        raise ValueError("Infeasible paired probabilities")
    m = np.arange(len(k))
    p = 0.5 * (1 + difference / q)
    # Conditional tail events X<=k and m-X<=k are disjoint.
    return binom.cdf(k, m, p) + binom.cdf(k, m, 1 - p)


def power(n, q, conditional):
    if not 0 <= n < len(conditional):
        raise ValueError("Missing conditional rejection probabilities")
    w = binom.pmf(np.arange(n + 1), n, q)
    if abs(w.sum() - 1) > 1e-9:
        raise ArithmeticError("Lost probability")
    return (w * conditional[: n + 1]).sum()


def required(k, q, delta, goal=0.8):
    conditional = given_counts(k, q, delta)
    # Discreteness can make power non-monotone. Search the full coarse grid.
    prev = 0
    for n in range(GRID, len(k), GRID):
        current = power(n, q, conditional)
        if current >= goal:
            return n, prev, current
        prev = current
    raise ValueError("Extend the planning grid")


def estimates():
    r = read(STUDY / "results/summary.csv")[0]
    example = (float(r["fixes_pct"]) + float(r["harms_pct"])) / 100
    k = tails(MAX_CASES)
    for q in [0.03, example, 0.10, 0.20]:
        for delta in [0.01, 0.005]:
            n, prev, value = required(k, q, delta)
            pairs = 5 * (PILOT + n)
            yield {
                "scenario": "stanford_mean" if q == example else "illustrative",
                "disagreement": q,
                "difference_pp": delta * 100,
                "alpha": ALPHA,
                "target_power": 0.8,
                "grid": GRID,
                "evaluation_cases": n,
                "previous_grid_power": prev,
                "power": value,
                "pilot_screen": PILOT,
                "pilot_labels": LABELS,
                "expected_eval_labels": q * n,
                "p95_eval_labels": int(binom.ppf(0.95, n, q)),
                "all_five_pair_judgments": pairs,
                "tokens_per_judgment": TOKENS,
                "assumed_tokens": pairs * TOKENS,
                "expected_hours_two_ratings_2min_each": (q * n + LABELS) * 4 / 60,
                "device_hours_at_1500_tokens_s": pairs * TOKENS / 1500 / 3600,
                "device_hours_at_10000_tokens_s": pairs * TOKENS / 10000 / 3600,
            }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("new_csv", type=Path)
    out = cli.parse_args().new_csv
    if out.exists():
        cli.error("Supply an unused output path")
    write(out, estimates())
