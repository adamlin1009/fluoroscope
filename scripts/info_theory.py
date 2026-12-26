"""Exact logical examples for the information comparison on five and seven seats.

There are no learned parameters, dataset inputs or simulated draws here.
Each of 15 patterns occurs twice in the 30-item hypothetical audit pool.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb

import numpy as np
from mono_rules import BALLOTS, MONOTONE, positive_weights


def observed():
    """Enumerate all subsets. Collapse identical occurrence counts only afterwards."""
    n = comb(30, 5)
    missing = np.array(list(combinations(range(30), 5)), dtype=np.int64)
    # Two copies of each split. Base three represents the number omitted.
    key = (3 ** (missing // 2)).sum(axis=1)
    keys, mass = np.unique(key, return_counts=True)
    count = 2 - (keys[:, None] // (3 ** np.arange(15))) % 3
    if len(missing) != n or mass.sum() != n or (count.sum(axis=1) != 25).any():
        raise ArithmeticError("Missing subset")
    return count, mass


def oracle(ref, count, mass):
    # All subsets have the same weight. For each key choose the better
    # action using the total count of correct predictions on that key.
    plus = Counter()
    minus = Counter()
    for p, accept in enumerate(ref):
        for n in range(3):
            key = (n, n * int(accept), 1 if p < 5 else 2)
            (plus if accept else minus)[key] += int(mass[count[:, p] == n].sum())
    total = sum(max(plus[k], minus[k]) for k in plus.keys() | minus.keys())
    return Fraction(total, 15 * int(mass.sum()))


def estimate(ref, pred, count, mass):
    """Expected test agreement under balanced test splits. Fit on observed items."""
    correct = (ref == pred).astype(np.int64)
    earned = count @ correct.T
    ties = earned == earned.max(axis=1, keepdims=True)
    if len(pred) > 5:
        size = np.where(ties, pred.sum(axis=1), 16)
        ties &= size == size.min(axis=1, keepdims=True)
        if not (ties.sum(axis=1) == 1).all():
            raise ArithmeticError("Expected unique sparsest fit")
    denom = ties.sum(axis=1)
    credit = mass * (ties @ correct.sum(axis=1))
    return sum(
        Fraction(int(credit[denom == n].sum()), int(n)) for n in np.unique(denom)
    ) / (15 * int(mass.sum()))


def minorities(seats):
    if seats < 3 or not seats % 2:
        raise ValueError("Expected an odd number of at least three seats")
    return [
        frozenset(s)
        for k in range(1, 1 + seats // 2)
        for s in combinations(range(seats), k)
    ]


def contributions(seats, accepted, pilot, test, b):
    """Exact signed gap components for a single noiseless monotone reference.

    Inputs are integer pilot and test masses, indexed by sets of dissenters.
    The returned fractions are the gains over majority-on-unseen for the
    sparsest monotone rule and for the best local rule, respectively.
    """
    patterns = minorities(seats)
    known = set(patterns)
    if not (set(pilot) | set(test) | set(accepted)) <= known:
        raise ValueError("Not a minority")
    if any(not a & b for a, b in combinations(accepted, 2)) or any(
        p <= s and s not in accepted for p in accepted for s in patterns
    ):
        raise ValueError("Inconsistent monotone reference")
    k, n = sum(pilot.values()), sum(test.values())
    if (
        not 0 <= b <= k
        or n < 1
        or any(
            type(v) is not int or v < 0 for pool in (pilot, test) for v in pool.values()
        )
    ):
        raise ValueError("Expected integer examples and a feasible budget")
    total = comb(k, b) * n
    forced = 0
    margins = Counter()
    for s in patterns:
        unseen = comb(k - pilot.get(s, 0), b)
        count = test.get(s, 0)
        if s in accepted:
            m = sum(pilot.get(a, 0) for a in accepted if a <= s)
            forced += count * (unseen - comb(k - m, b))
            margins[len(s)] += count * unseen
        else:
            margins[len(s)] -= count * unseen
    return Fraction(forced, total), Fraction(
        sum(max(0, v) for v in margins.values()), total
    )


def seven():
    """One label, seven judges, reference is a majority of the first three."""
    patterns = minorities(7)
    positive = {s for s in patterns if len(s & {0, 1, 2}) >= 2}
    population = dict.fromkeys(patterns, 1)
    a, b = contributions(7, positive, population, population, 1)
    # Count each prediction from each possible labeled ballot on every other
    # ballot. Separately optimize the local mapping over these observations.
    actual = 0
    cells = Counter()
    for sampled in patterns:
        for test in patterns:
            found = sampled in positive and sampled <= test
            actual += int(found == (test in positive))
            n = int(test == sampled)
            cells[len(test), n, n * int(sampled in positive), test in positive] += 1
    local = sum(
        max(cells[i, n, w, True], cells[i, n, w, False])
        for i, n, w in {key[:3] for key in cells}
    )
    gap = Fraction(actual - local, len(patterns) ** 2)
    if a - b != gap or gap != Fraction(15, 63**2):
        raise ArithmeticError("Seven-seat example differs")
    return gap


def verify():
    count, mass = observed()
    w = np.stack([positive_weights(x) for x in MONOTONE])
    decisions = (w @ BALLOTS.T) > 0
    seats = BALLOTS.T > 0
    designated = seats[0]
    triangle = seats[:3].sum(axis=0) >= 2
    miss = Fraction(comb(28, 25), comb(30, 25))
    both = Fraction(comb(26, 25), comb(30, 25))
    result = {}
    for ref in decisions:
        k = int(ref.sum())
        best = oracle(ref, count, mass)
        weighted = estimate(ref, decisions, count, mass)
        patterns = minorities(5)
        population = dict.fromkeys(patterns, 2)
        accepted = {p for p, yes in zip(patterns, ref, strict=True) if yes}
        extra, local = contributions(5, accepted, population, population, 25)
        if weighted - best != extra - local:
            raise ArithmeticError("General formula differs from enumeration")
        if best != 1 - miss * k / 15:
            raise ArithmeticError("Shared local bound differs")
        if ref[:5].any():
            if weighted != 1 - (miss + 4 * both) / 15:
                raise ArithmeticError("Delegation differs")
        elif best != weighted:
            raise ArithmeticError("Unexpected advantage with a pair-only reference")
        if np.array_equal(ref, designated) or np.array_equal(ref, triangle):
            name = "one" if ref[:5].any() else "three"
            chosen = estimate(ref, seats, count, mass)
            if chosen != (1 if name == "one" else Fraction(11, 15)):
                raise ArithmeticError("Selected seat differs")
            result[name] = weighted, best, chosen
    if len(result) != 2:
        raise ArithmeticError("Missing example")
    return result


if __name__ == "__main__":
    for key, (vote, local, selected) in verify().items():
        print(
            key,
            "weighted",
            vote,
            "local",
            local,
            "single",
            selected,
            "gaps",
            vote - local,
            vote - selected,
        )
    print("Seven seats, no delegation. Gap", seven())
