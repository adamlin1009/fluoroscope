"""Two logical counterexamples on every possible split of a five-voter team.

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
