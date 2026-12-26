"""Finite certificates for binary panels with a fair joint order flip.

Counts are *errors*. Each row describes one comparison under two orders.
Only the assignment of these orders to judges can change between policies.
"""

from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import comb


def half_size(n):
    if not isinstance(n, int) or n < 3 or n % 2 != 1:
        raise ValueError("Expected an odd panel size of at least three")
    return n // 2


def reversal_limit(n, p=F(3, 4)):
    """Sharp for equal accuracy p with unchanged pairs and unanimity.

    Also an upper bound if p is just the mean individual accuracy.
    No preassigned value of unanimity or of any pair table is assumed.
    """
    m = half_size(n)
    p = F(p)
    if not 0 <= p <= 1:
        raise ValueError("Accuracy must be a probability")
    return min(F(1, 2), n * (m + 2) * min(p, 1 - p) / (m * m + 5 * m + 3))


def proper_limit(accuracies):
    """Largest absolute majority shift with all proper joint tables fixed."""
    p = [F(x) for x in accuracies]
    m = half_size(len(p))
    minority = min(min(p), 1 - max(p))
    if minority < 0:
        raise ValueError("Invalid member probability")
    return comb(2 * m, m) * minority / (2 ** (len(p) - 2))


def bound_rows(n, p=F(3, 4)):
    """Sharp examples as {(errors L0, L1, R0, R1): probability}.

    The groups have sizes m and m+1. For each item independently rotate
    member names in each group before applying the two fixed policies.
    """
    m = half_size(n)
    q = 1 - F(p)
    if not 0 <= q <= 1:
        raise ValueError("Invalid probability")
    edge = F(m * m + 5 * m + 3, 2 * n * (m + 2))
    if m == 1:
        base = {(0, 1, 0, 1): F(1, 2), (0, 1, 2, 1): F(1, 2)}
    else:
        t = F((m - 1) * (m + 1) ** 2, m * m * n)
        base = {
            (0, 1, 0, m): F(1, m + 2),
            (0, 1, 1, m): m * (1 - t) / (m + 2),
            (1, m, 0, 1): m * t / (m + 2),
            (0, m, m + 1, 1): F(1, m + 2),
        }
    # Below edge add all-correct cases. Above 1-edge do the reverse.
    # Between the two edge constructions interpolate without losing any gain.
    if q <= edge:
        low, high = q / edge, F(0)
    elif q >= 1 - edge:
        low, high = F(0), (1 - q) / edge
    else:
        low = (1 - edge - q) / (1 - 2 * edge)
        high = 1 - low
    rows = defaultdict(F)
    for (a, b, c, d), mass in base.items():
        rows[a, b, c, d] += low * mass
        # Complement all votes and exchange the original and alternative
        # schedules by reversing just the right group's output table.
        rows[m - a, m - b, m + 1 - d, m + 1 - c] += high * mass
    if low + high < 1:
        z = (0, 0, 0, 0) if q <= edge else (m, m, m + 1, m + 1)
        rows[z] += 1 - low - high
    return {k: v for k, v in rows.items() if v}


def profile_seven():
    """Seven members at 75%, with all confidence thresholds held fixed."""
    return {
        row: F(k, 204)
        for row, k in (
            ((0, 0, 0, 0), 78),
            ((0, 3, 0, 1), 21),
            ((0, 1, 1, 3), 10),
            ((1, 3, 0, 1), 32),
            ((0, 1, 2, 3), 42),
            ((0, 3, 4, 1), 21),
        )
    }


def ballots(n, rows):
    """Recover actual labeled error vectors and their exact probabilities."""
    m = half_size(n)
    if sum(rows.values()) != 1 or min(rows.values()) < 0:
        raise ValueError("Invalid distribution")
    for (a, b, c, d), weight in rows.items():
        if min(a, b, c, d) < 0 or max(a, b) > m or max(c, d) > m + 1:
            raise ValueError("Impossible group count")
        for i, j, o in product(range(m), range(m + 1), range(2)):
            left = tuple(int((k + i) % m < (a, b)[o]) for k in range(m))
            right = tuple(int((k + j) % (m + 1) < (c, d)[o]) for k in range(m + 1))
            swapped = tuple(int((k + j) % (m + 1) < (d, c)[o]) for k in range(m + 1))
            yield left + right, left + swapped, weight / (2 * m * (m + 1))


def check_rows(n, p, rows, *, full_profile=False):
    """Independently count all member, pair and margin events in the examples."""
    m = half_size(n)
    old, new = defaultdict(F), defaultdict(F)
    for a, b, w in ballots(n, rows):
        old[a] += w
        new[b] += w

    def marginals(d):
        joint = defaultdict(F)
        for bits, w in d.items():
            for i, j in combinations(range(n), 2):
                joint[i, j, bits[i], bits[j]] += w
        return joint

    if marginals(old) != marginals(new):
        raise ArithmeticError("Changed pairwise table")

    def report(d):
        if sum(d.values()) != 1 or any(
            sum(w for bits, w in d.items() if bits[i] == 0) != p for i in range(n)
        ):
            raise ArithmeticError("Changed individual accuracy")
        masses = [
            sum((w for bits, w in d.items() if sum(bits) == k), F(0))
            for k in range(n + 1)
        ]
        return (
            sum(masses[: m + 1]),
            [masses[k] + masses[n - k] for k in range(m + 1)],
            masses[n],
        )

    ma, ua, wa = report(old)
    mb, ub, wb = report(new)
    if ua[0] != ub[0] or (full_profile and ua != ub):
        raise ArithmeticError("Changed required confidence histogram")
    return ma, mb, ua[0], wa, wb


def count_certificate(n):
    """Exhaust the upper inequality on every equal-sum pair of error counts."""
    m = half_size(n)
    D = m * m + 5 * m + 3

    def change(old, new, j):
        return sum(int(x in (j, n - j)) for x in old) - sum(
            int(x in (j, n - j)) for x in new
        )

    tested = 0
    for total in range(2 * n + 1):
        possibilities = range(max(0, total - n), total // 2 + 1)
        for a, c in product(possibilities, repeat=2):
            b, d = total - a, total - c
            gain = (a > m) + (b > m) - (c > m) - (d > m)
            old, new = (a, b), (c, d)
            du = change(old, new, 0)
            pairs = comb(a, 2) + comb(b, 2) - comb(c, 2) - comb(d, 2)
            if abs(gain) > 1 or D * gain > (m + 2) * total + (m + 1) * du + pairs:
                raise ArithmeticError((n, a, b, c, d))
            if n == 7 and 17 * gain > 3 * total + 6 * du + change(old, new, 1) - change(
                old, new, 2
            ):
                raise ArithmeticError("Seven-member margin certificate failed")
            tested += 1
    return tested
