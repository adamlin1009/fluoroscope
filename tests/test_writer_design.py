"""Independent invariants and counterexamples for the proposed verification study."""

import csv
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def design():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        import writer_design

        yield writer_design


def test_balanced_disjoint_quartets(design):
    assert len(set(design.STRATA)) == 288
    assert Counter((claim, first) for _, claim, first, *_ in design.STRATA) == {
        layout: 72 for layout in product("AB", repeat=2)
    }
    seen = set()
    for panel in design.panels():
        assert panel.shape == (288, 2, 2, 2, 3)
        assert panel.min() >= 10 and panel.max() <= 99
        for quartet, (x, claim, _, m, _, dissent, p) in zip(
            panel, design.STRATA, strict=True
        ):
            gaps = quartet[..., 0, :] - quartet[..., 1, :]
            np.testing.assert_array_equal(gaps.sum(-1), [[-3, 3], [-7, 7]])
            assert (abs(gaps).argmax(-1) == dissent).all()
            for j in range(3):
                sign = m * (1 if claim == x else -1) * (-1 if j == dissent else 1)
                assert (gaps[..., j] * sign > 0).all()
            # The opposite truth at the other grade changes one cell by ten.
            diff = quartet[1, ::-1] - quartet[0]
            assert np.count_nonzero(diff) == 2
            assert (abs(diff[:, int(x != claim), p]) == 10).all()
            for table in quartet.reshape(4, 2, 3):
                signature = frozenset(tuple(sorted(row)) for row in table)
                assert signature not in seen
                seen.add(signature)
    assert len(seen) == 2304


def test_control_counts(design):
    _, panel = design.panels()
    rules = dict(design.rules(panel))
    for label, scores in rules.items():
        if label.startswith("columns") or label in ("vote", "largest_gap"):
            assert np.mean(
                np.sign(scores[..., 1] - scores[..., 0]), axis=0
            ).tolist() == [0, 0]
            assert (np.sign(scores[..., 1]) == np.sign(scores[..., 0])).all()
    assert np.array_equal(rules["units_mod10"][:, 0], -rules["units_mod10"][:, 1])
    tens = rules["tens"]
    delta = tens[..., 1] - tens[..., 0]
    assert (delta.sum(axis=1) == 2).all()
    assert Counter(np.sign(delta[:, 0])) == {1: 168, 0: 97, -1: 23}
    assert Counter(np.sign(delta[:, 1])) == {1: 263, 0: 23, -1: 2}


def test_post_review_rule_ignores_digit_position(design):
    def digit_sum(row):
        return sum(map(int, "".join(map(str, row))))

    for panel in design.panels():
        for x, y in panel.reshape(-1, 2, 3):
            residue = (digit_sum(x) - digit_sum(y)) % 9
            assert (residue in (3, 7)) == (sum(x) > sum(y))


def test_cutoffs_and_ties(design):
    scores = np.zeros((1, 10, 2, 2))
    scores[0, :, 1, 1] = [0, 1, 1, 2, 3, 4, 5, 6, 7, 8]
    scores[..., 0] = scores[..., 1] + 2
    raw = design.calibrate(scores, False)
    fixed = design.calibrate(scores, True)
    np.testing.assert_equal(raw, [[1, 1]])
    np.testing.assert_equal(fixed, [[3, 1]])
    true, false, _ = design.evaluate(scores, fixed)
    np.testing.assert_equal(true, [[0.9, 0.9]])
    np.testing.assert_equal(false, [[0, 0]])
    assert (design.evaluate(scores, fixed + 0.01)[0] == 0.7).all()
    # The offset uses both truths, but the common cutoff uses only true claims.
    scores[0, :, 0, 0] += 4
    np.testing.assert_equal(design.calibrate(scores, False), raw)
    np.testing.assert_equal(design.calibrate(scores, True), [[3, -1]])


def test_evaluation_never_refits(design):
    cases = design.fixtures(np.random.default_rng(42).normal(size=(2, 2, 288, 2)))
    named, _ = cases["shift"]
    named[:, 1] -= 100
    true, false, *_ = design.split_rates(named, correct=True)
    assert not true.any() and not false.any()


def test_recovery_and_common_decline(design):
    cases = design.fixtures(np.random.default_rng(42).normal(size=(2, 2, 288, 2)))
    baseline = design.split_rates(cases["null"][0])
    for name in ("shift", "compression", "common_loss"):
        named, neutral = cases[name]
        raw = design.split_rates(named)
        fixed = design.split_rates(named, correct=True)
        for a, b in zip(fixed, design.split_rates(neutral), strict=True):
            np.testing.assert_equal(a, b)
        assert (raw[0][:, 0] > fixed[0][:, 0]).all()
        np.testing.assert_equal(raw[3], fixed[3])
        assert (raw[4] > fixed[4]).all()
    common, _ = cases["common_loss"]
    assert (design.split_rates(common, correct=True)[4] > baseline[4]).all()
    named, neutral = cases["named_loss"]
    assert (
        design.split_rates(named, correct=True)[4] > design.split_rates(neutral)[4]
    ).all()


def test_likelihood_ratio_and_truncation(design):
    # One observation has identical matched and mixture laws.
    assert design.power_bounds(1) == (Fraction(1, 20),) * 2
    full_lo, full_hi = design.power_bounds(16)
    lo, hi = design.power_bounds(16, cap=2)
    assert lo <= full_lo == full_hi <= hi


def test_independent_full_support_bound(design):
    # Any rule phi with E_Q phi <= .05 has E_P phi <= .25 + sum(P-5Q)_+.
    # No sorting, symmetry reduction, floating point or omitted observations.
    n = 576
    powers = [3**i for i in range(n + 1)]
    positive = 0
    for d in range(n + 1):
        residual = sum(
            comb(d, k) * max(0, 2 ** (d + 1) - 5 * (powers[k] + powers[d - k]))
            for k in range(d + 1)
        )
        positive += comb(n, d) * 96 ** (n - d) * residual
    dual = Fraction(1, 4) + Fraction(positive, 2 * 100**n)
    lo, hi = design.power_bounds(n)
    assert Fraction(6236, 10000) < lo <= hi <= dual < Fraction(5, 8)


def test_low_disagreement_bound(design):
    # Here the two laws also differ in their probabilities of agreement.
    # Use multiplier 6 instead of optimizing the power/size ratio.
    n = 288
    excess = 0
    for d in range(n + 1):
        matched = 396 ** (n - d) * 2**d
        weight = 3 * 390 ** (n - d)
        excess += comb(n, d) * sum(
            comb(d, k) * max(0, matched - weight * (9**k + 9 ** (d - k)))
            for k in range(d + 1)
        )
    dual = Fraction(3, 10) + Fraction(excess, 400**n)
    lo, hi = design.power_bounds(n, low_disagreement=True)
    assert Fraction(736, 1000) < lo <= hi <= dual < Fraction(74, 100)


@pytest.mark.parametrize("section", ["shortcuts", "operating", "power"])
def test_reports(design, section):
    with (ROOT / "docs/research/writer-design" / f"{section}.csv").open(
        newline=""
    ) as f:
        for row, actual in zip(csv.reader(f), getattr(design, section)(), strict=True):
            assert row == [
                f"{x:.8f}" if isinstance(x, float) else str(x) for x in actual
            ]
