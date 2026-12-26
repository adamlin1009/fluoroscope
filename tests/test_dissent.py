"""Exhaustive finite decisions for binary three-member panels."""

from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def design():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import dissent_design

        yield dissent_design


def exact_risk(m, n):
    scores = []
    for w in range(m + 1):
        counts = []
        for sample in combinations(range(m), n):
            wins = sum(x < w for x in sample)
            signed = 2 * wins - n
            wrong = 1 if not signed else 2 * int((2 * w - m) * signed < 0)
            counts.append(wrong)
        scores.append(Fraction(abs(2 * w - m) * sum(counts), 2 * len(counts)))
    return max(scores)


@pytest.mark.parametrize("m", range(12))
def test_exact_worst(design, m):
    for n in range(m + 1):
        assert design.worst(m, n) == exact_risk(m, n)
        if n and not n % 2:
            assert design.worst(m, n) == design.worst(m, n - 1)


@pytest.mark.parametrize(
    "sizes", [(0, 0, 0), (0, 3, 4), (5, 2, 7), (1, 1, 2), (6, 6, 6), (9, 3, 2)]
)
def test_allocation_matches_integer_search(design, sizes):
    for b in range(sum(sizes) + 3):
        choices = [
            k
            for k in product(*(range(i + 1) for i in sizes))
            if sum(k) == min(b, sum(sizes))
        ]
        best = min(choices, key=lambda t: (design.loss(sizes, t), tuple(-v for v in t)))
        assert design.allocate(sizes, b, "minimax") == best
        for rule in ("balanced", "proportional"):
            actual = design.allocate(sizes, b, rule)
            assert actual in choices
            assert design.loss(sizes, actual) >= design.loss(sizes, best)


def test_size_validation_and_rounding(design):
    for z in ((1, 2), (-1, 2, 3), (1, 2, 2.5)):
        with pytest.raises(ValueError):
            design.allocate(z, 5, "minimax")
    with pytest.raises(ValueError):
        design.worst(2, 3)
    assert design.allocate((60, 30, 10), 25, "proportional") == (15, 8, 2)
    assert design.allocate((60, 1, 10), 15, "balanced") == (7, 1, 7)
    assert design.worst(8, 1) == 1
    assert design.worst(7, 7) == 0
    assert design.worst(7, 0) == Fraction(7, 2)


def test_dissent_partitions(design):
    from dissent_allocate import patterns

    votes = np.array(list(product((0, 1), repeat=3)))
    result = patterns(votes)
    assert result.sum(axis=1).tolist() == [0, 1, 1, 1, 1, 1, 1, 0]
    assert np.array_equal(result, patterns(1 - votes))
    assert result.sum(axis=0).tolist() == [2, 2, 2]
    with pytest.raises(ValueError):
        patterns(np.ones((3, 3)) * 0.5)
