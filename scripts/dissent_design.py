"""Fixed, label-blind allocation for the three disagreement patterns.

Risks are in numbers of cases on the pilot. Divide by the number of all
pilot cases for average loss. Computations up to the final average are exact.
"""

import math
from fractions import Fraction
from functools import cache


@cache
def worst(m, n):
    """Largest expected loss relative to the better action on a stratum."""
    if not 0 <= n <= m:
        raise ValueError("Impossible stratum size or draw")
    if n == 0:
        return Fraction(m, 2)
    if n % 2 == 0:
        # Dropping one random observation changes a tied vote into a fair coin.
        return worst(m, n - 1)
    # By symmetry only W <= floor(M/2) is needed. As one loss becomes a win,
    # only samples containing that item and exactly t-1 other wins can cross.
    t = (n + 1) // 2
    tail = value = 0
    for w in range(t, m // 2 + 1):
        tail += math.comb(w - 1, t - 1) * math.comb(m - w, n - t)
        value = max(value, (m - 2 * w) * tail)
    return Fraction(value, math.comb(m, n))


def allocations(sizes, budget):
    """All fixed allocations for three disjoint strata, highest first."""
    a, b, c = sizes
    for i in range(min(a, budget), max(-1, budget - b - c - 1), -1):
        rest = budget - i
        for j in range(min(b, rest), max(-1, rest - c - 1), -1):
            yield i, j, rest - j


def loss(sizes, draws):
    return sum(worst(k, n) for k, n in zip(sizes, draws, strict=True))


def allocate(sizes, cap, rule):
    if (
        len(sizes) != 3
        or not all(isinstance(n, int) and n >= 0 for n in sizes)
        or not isinstance(cap, int)
        or cap < 0
    ):
        raise ValueError("Three nonnegative sizes and an integer budget required")
    total = sum(sizes)
    b = min(total, cap)
    if b == total:
        return tuple(sizes)
    if rule == "balanced":
        draws = [0, 0, 0]
        while sum(draws) < b:
            for i, n in enumerate(sizes):
                if draws[i] < n and sum(draws) < b:
                    draws[i] += 1
        return tuple(draws)
    if rule == "proportional":
        draws = [n * b // total for n in sizes]
        order = sorted(range(3), key=lambda i: -(sizes[i] * b % total))
        for i in order[: b - sum(draws)]:
            draws[i] += 1
        return tuple(draws)
    if rule != "minimax":
        raise ValueError("Unknown allocation rule")
    # Give each risk a common integer scale to compare sums with no tie tolerance.
    costs = [[worst(n, k) for k in range(min(b, n) + 1)] for n in sizes]
    base = math.lcm(*(c.denominator for part in costs for c in part))
    scaled = [[c.numerator * (base // c.denominator) for c in part] for part in costs]
    a, d, c = scaled
    return min(allocations(sizes, b), key=lambda t: a[t[0]] + d[t[1]] + c[t[2]])
