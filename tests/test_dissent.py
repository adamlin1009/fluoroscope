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


def brute_choices(sizes, wins, b, counts=None):
    """Enumerate actual individual samples rather than integrating probabilities."""
    items = [
        (j, 1 if h < w else -1)
        for j, (m, w) in enumerate(zip(sizes, wins, strict=True))
        for h in range(m)
    ]
    policies = []
    for chosen in combinations(items, min(b, len(items))):
        draw = [[s for h, s in chosen if h == j] for j in range(3)]
        if counts is not None and tuple(map(len, draw)) != counts:
            continue
        scores = [
            Fraction(
                sum(sample) * (m if counts else 1),
                len(sample) if sample and counts else 1,
            )
            for m, sample in zip(sizes, draw, strict=True)
        ]
        action = np.zeros((4, 3))
        for j, score in enumerate(scores):
            if sizes[j]:
                action[0, j] = (score > 0) + 0.5 * (score == 0)
                action[1, j] = score > 0
        winner = scores.index(max(scores))
        action[2, winner] = scores[winner] > 0
        action[3, winner] = 1
        policies.append(action)
    return np.mean(policies, axis=0)


@pytest.mark.parametrize(
    "sizes,wins",
    [
        ((0, 0, 0), (0, 0, 0)),
        ((3, 2, 0), (2, 0, 0)),
        ((2, 2, 2), (1, 1, 1)),
        ((3, 2, 4), (2, 2, 2)),
        ((2, 3, 4), (0, 0, 1)),
        ((0, 3, 2), (0, 1, 2)),
    ],
)
def test_all_four_rules_match_actual_subsets(design, sizes, wins):
    import dissent_fit as d

    for b in range(sum(sizes) + 2):
        p = d.uniform(sizes, wins, b)
        np.testing.assert_allclose(p, brute_choices(sizes, wins, b), atol=1e-13)
        for counts in design.allocations(sizes, min(b, sum(sizes))):
            got = d.fixed(sizes, wins, counts)
            np.testing.assert_allclose(
                got, brute_choices(sizes, wins, b, counts), atol=1e-13
            )


def test_pilot_corner_cases(design):
    import dissent_fit as d

    assert d.incumbent(0, 0, 0) == 1
    assert d.incumbent(4, 2, 4) == 1
    assert d.incumbent(4, 1, 4) == 0
    assert d.incumbent(5, 3, 1) == pytest.approx(3 / 5)
    p = d.fixed((100, 20, 10), (100, 20, 10), (1, 2, 3))
    np.testing.assert_allclose(p[2:], [[1, 0, 0], [1, 0, 0]])
    for v in [(2, 1, 3), (2, 3, 1), (2, -1, 1)]:
        with pytest.raises(ValueError):
            d.mass(*v)
    with pytest.raises(ArithmeticError):
        d.clean(np.zeros((4, 3)))


def test_enumerate_tie_resolution_and_correctness(design):
    import dissent_evaluate as d

    x = np.array(list(product((0, 0.5, 1), repeat=3)))
    for reference in (0, 1):
        maj, delta = d.differences(x, np.full(len(x), reference), np.array([[0, 1, 2]]))
        for i, row in enumerate(x):
            scenarios = list(product(*[(0, 1) if a == 0.5 else (a,) for a in row]))
            success = [(sum(s) >= 2) == reference for s in scenarios]
            assert maj[i] == 100 * np.mean(success)
            for j in range(3):
                own = [s[j] == reference for s in scenarios]
                assert delta[i, 0, j] == 100 * np.mean(own) - maj[i]


def test_oracle_matches_all_eight_options(design):
    import dissent_evaluate as d

    gains = np.array(list(product((-1, 0, 1, 3), repeat=3)))
    counts, single, four, eight = d.ceiling(gains)
    for i, row in enumerate(gains):
        scores = [sum(row * np.array(a)) for a in product((0, 1), repeat=3)]
        assert eight[i] == max(scores)
        assert four[i] == max(0, *row)
        assert single[i] == max(row)
        assert counts[i] == sum(x > 0 for x in row)
    with pytest.raises(ValueError):
        d.ceiling(np.zeros((3, 2)))


def test_check_conditional_resampling(design):
    import dissent_evaluate as d

    y = np.repeat([1, 2, 3], 3)
    x = np.column_stack((y, -y))
    lo, hi = d.bootstrap(x, y, 95071, n=400)
    assert lo[0] == -hi[1] and lo[1] == -hi[0]
    assert lo[0] <= 2 <= hi[0]


def test_resampling_acceleration_against_exact(design):
    from dissent_fit import fixed
    from dissent_resample import batch_choices, budgets

    rng = np.random.default_rng(1521)
    for b in (5, 15, 25):
        m = np.vstack(
            (
                rng.integers(b + 1, 1200, (250, 3)),
                rng.integers(0, b + 3, (30, 3)),
                [[35, 35, 35], [0, 0, 0], [60, 0, 100], [b + 1] * 3],
            )
        )
        w = rng.integers(0, m + 1)
        n = budgets(m, b)
        got = batch_choices(m, w, n)
        for i in range(len(n)):
            sizes = tuple(m[i].tolist())
            expect = design.allocate(sizes, b, "minimax")
            assert tuple(n[i]) == expect
            p = fixed(sizes, w[i].tolist(), expect)
            np.testing.assert_allclose(got[i], p[[0, 2, 3]].T, atol=1e-12)
    with pytest.raises(ValueError):
        budgets(np.array([[50, 50, 25]]), 10)


def test_resampling_even_and_tied_scores(design):
    from dissent_fit import fixed
    from dissent_resample import batch_choices

    m = np.array([[15, 15, 15], [8, 0, 3], [4, 20, 9], [0, 5, 5]])
    w = m // 2
    n = np.array([[4, 4, 4], [5, 0, 2], [0, 7, 6], [0, 0, 0]])
    got = batch_choices(m, w, n)
    for i in range(len(n)):
        expected = fixed(m[i].tolist(), w[i].tolist(), n[i].tolist())
        np.testing.assert_allclose(got[i], expected[[0, 2, 3]].T, atol=1e-13)


def test_direct_grouping_of_repeated_summaries(design):
    from dissent_raw_check import matches

    rows = [
        {"id": i, "chosen": a, "rejected": b, "prompt": [{"content": source}]}
        for i, a, b, source in (
            (7, " aa ", "bb", "document"),
            (2, "bb", "aa", " document"),
            (8, "aa", "bb", "other"),
            (9, "aa", "bb", "other"),
            (1, "aa", "cc", "document"),
        )
    ]
    assert matches(rows) == {"2": (2, 1), "8": (2, 0), "1": (1, 0)}


def test_joint_policy_choices_and_regrets(design):
    from dissent_checks import paired

    gain = np.array([3.0, -2.0, 1.0])
    rec = paired((3, 3, 3), (3, 3, 3), (1, 1, 1), gain)
    assert rec["identical_pct"] == 0
    assert rec["eight_worse_pct"] == 100
    assert rec["extra_help_pp"] == 1
    assert rec["extra_harm_pp"] == -2
    assert rec["difference_pp"] == -1
    rec = paired((4, 4, 4), (2, 2, 2), (1, 1, 1), gain)
    assert rec["identical_pct"] == 50
    assert rec["eight_better_pct"] == 25
    assert rec["eight_worse_pct"] == 25
    with pytest.raises(ValueError):
        paired((4, 4, 4), (2, 2, 2), (2, 1, 1), gain)
