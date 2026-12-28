"""Validate finite nuisance bounds independently of the hypergeometric library."""

from math import comb, isclose

import pytest

from studies.escalation_audit.conditional import conditional_choice, evaluate, threshold


def tail(t, p, m, x):
    return sum(comb(p, j) * comb(t - p, m - j) for j in range(x, m + 1)) / comb(t, m)


def test_cutoffs_small_every_feasible_population():
    for n in (7, 16, 25, 46):
        for m in range(1, n + 1):
            for k in (0, 1, 4):
                for beta in (0, 0.001):
                    pool = [
                        t
                        for t in range(m, n + 1)
                        if min(
                            sum(comb(t, j) for j in range(m + 1)),
                            sum(comb(t, j) for j in range(m, t + 1)),
                        )
                        >= beta * 2**t / 2
                    ]
                    cut = threshold(m, n, k, beta)

                    def limit(x, pool=pool, m=m, k=k, beta=beta):
                        return beta + max(
                            (tail(t, min(t, (t + k) // 2), m, x) for t in pool),
                            default=1,
                        )

                    if cut <= m:
                        assert limit(cut) < 0.025
                    assert limit(cut - 1) >= 0.025 - 1e-12


def test_size_all_nulls_conflicting_or_not():
    n = 25
    for k in (0, 2, 7):
        for beta in (0, 0.001):
            for total in range(n + 1):
                p = min(total, (total + k) // 2)
                pos, neg = evaluate(p, total - p, n, k, beta)
                assert pos <= 0.025 + 1e-11
                if p * 2 - total <= k and total - 2 * p <= k:
                    assert pos + neg <= 0.05 + 1e-11
                if total == n:
                    expected = (
                        sum(
                            comb(p, i) * comb(total - p, j)
                            for i in range(p + 1)
                            for j in range(total - p + 1)
                            if conditional_choice(i, j, n, k, beta) == 1
                        )
                        / 2**total
                    )
                    assert isclose(expected, pos, abs_tol=1e-12)
    assert conditional_choice(0, 0, 0) == 0
    with pytest.raises(ValueError):
        conditional_choice(9, 1, 8)
