"""Finite examples for odd panels with constant proper marginal tables."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path

from consensus_data import write

from fluoroscope.consensus import thresholds


def construction(blocks):
    """Generate ballots using the same table and only two order allocations.

    Last underlying judge is stable. The others use opposite slots on some
    items. All references are the second canonical candidate. Each item is
    evaluated in both global orientations. Replicas receive identical orders.
    """
    k = sum(blocks)
    n = len(blocks)
    if k % 2 != 1 or n < 3 or n % 2 != 1 or min(blocks) < 1:
        raise ValueError("Choose an odd number of blocks and members")
    out = []
    for change in (0, 1):
        rows = []
        for bits in product((0, 1), repeat=n - 1):
            stable = 1 - sum(bits) % 2
            for coin in (0, 1):
                votes = [
                    x ^ coin ^ (change if j == 0 else 0) for j, x in enumerate(bits)
                ]
                votes.append(stable)
                rows.append(
                    tuple(
                        y
                        for bit, count in zip(votes, blocks, strict=True)
                        for y in [bit] * count
                    )
                )
        rows.extend([(1,) * k] * len(rows))
        out.append(rows)
    return out


def histogram(rows, indices):
    return Counter(tuple(b[i] for i in indices) for b in rows)


def count(rows):
    n = len(rows[0])
    m = n // 2
    majority, auto, wrong = thresholds(rows)
    # Count each ballot separately, including very low probability cases.
    for i, b in enumerate(rows):
        if sum(b) != m + int(majority[i]) + int(auto[i].sum()) - 2 * int(
            wrong[i].sum()
        ):
            raise ArithmeticError("Threshold identity")
    return [
        Fraction(int(x), len(rows))
        for x in [majority.sum(), *auto.sum(0), *wrong.sum(0)]
    ]


def example(blocks):
    a, b = construction(blocks)
    n = sum(blocks)
    degree = len(blocks) - 1
    for size in range(1, degree + 1):
        for members in combinations(range(n), size):
            if histogram(a, members) != histogram(b, members):
                raise ArithmeticError("Changed lower-order marginal")
    before = count(a)
    after = count(b)
    m = n // 2
    if before[1 : 1 + m] != after[1 : 1 + m]:
        raise ArithmeticError("Changed margin frequencies")
    if any(sum(r[j] for r in a) * 4 != 3 * len(a) for j in range(n)):
        raise ArithmeticError("Wrong individual means")
    gap = after[0] - before[0]
    shift = after[-1] - before[-1]
    if n == len(blocks):
        if gap != (-1) ** (m + 1) * comb(2 * m, m) * shift:
            raise ArithmeticError("Top interaction sign")
        if shift != Fraction(1, 2**n):
            raise ArithmeticError("Did not attain bound at 75 percent")
    return [
        {
            "members": n,
            "block_sizes": "-".join(map(str, blocks)),
            "fixed_through": degree,
            "assignment": s,
            "threshold": m + 1 + l,
            "correct_each": 0.75,
            "majority": float(p[0]),
            "coverage": float(p[l]),
            "wrong_fraction": float(p[l + m]),
            "risk": float(p[l + m] / p[l]),
        }
        for p, s in [(before, "shared"), (after, "reverse_first_block")]
        for l in range(1, m + 1)
    ]


def verify():
    # Check the identity on every possible correctness ballot.
    for n in (3, 5, 7):
        count(list(product((0, 1), repeat=n)))
    return [
        r
        for blocks in ((1,) * 3, (1,) * 5, (1,) * 7, (2, 2, 1), (2, 2, 1, 1, 1))
        for r in example(blocks)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    write(p.parse_args().out, verify())
