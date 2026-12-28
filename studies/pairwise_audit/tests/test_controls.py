from itertools import product

import numpy as np
import pytest

from studies.pairwise_audit.completions import joint, moments, ratio_bounds
from studies.pairwise_audit.design import (
    counts,
    index,
    WEIGHTS,
    TOTAL,
    SLOTS,
    tables,
    W,
    E,
    U,
    C,
    A,
    B,
    STARTS,
)
from studies.pairwise_audit.work import work
from studies.pairwise_audit.reviews.validate_limits import vertices
from studies.pairwise_audit.stress import MARGINS, TARGET, extreme
from studies.pairwise_audit.decision import segments
from studies.pairwise_audit.confirmation import repeated_law, sizing


def test_bank_completion_matches_joint_exhaustion():
    x = np.array([[1, 0, 2, 0, 2, 0], [0, 0, 1, 2, 0, 0], [1, 2, 0, 1, 1, 1]])
    positions = STARTS[[0, 1, 3, 7, 12]]
    rows = x[:, positions].transpose(1, 0, 2)
    choices, n = joint(rows, positions)
    possible = set()
    for q in product(range(2), repeat=4):
        y = x.copy()
        y[x == 2] = q
        v = moments(counts()[index(y[:, positions].transpose(1, 0, 2))]).sum(0)
        possible.add(tuple(v))
    assert n == 16 and set(map(tuple, choices)) == possible
    # Every contingency uses the same bit when a slot appears several times.
    duplicate = np.repeat(rows[:1], 2, axis=0)
    v, _ = joint(duplicate, np.repeat(positions[:1], 2, axis=0))
    assert (v % 2 == 0).all()


def test_pooled_fractional_optima():
    fixed = np.array([3, 1, 0])
    x = np.array([[3, -1, 2], [2, 1, -1], [1, 0, 0], [4, 2, 0]])
    for j in (1, 2):
        exact = [(fixed + a + b)[j] / (fixed + a + b)[0] for a, b in product(x[:2], x[2:])]
        assert ratio_bounds(fixed, x, np.array([0, 2]), j) == pytest.approx(
            [min(exact), max(exact)]
        )
    assert ratio_bounds(np.zeros(3), np.zeros((1, 3)), np.array([0]), 1) == [None, None]


def test_costs_timing_and_retry():
    # One delayed slot and a possible retry. Reusing one slot does not eliminate reader calls.
    cube = np.zeros((2, 3, 3, 9))
    cube[:, :, :, 6] = 1
    cube[:, :, :, 0] = 1
    cube[:, 0, 0, 0] = 2
    cube[..., 8] = np.arange(9).reshape(3, 3) % 3 == 2
    blind = np.zeros((2, 3, 9))
    blind[..., 6] = blind[..., 0] = 1
    result = work(cube, blind)
    assert result["A"][0, 0] == pytest.approx(3 + 1 / 3)
    assert result["blind_llama"][0, 0] == 3
    assert result["pair"][0, 0] == pytest.approx(2 + 2 / 9)
    for i, k in enumerate(["A", "B", "later", "earlier", "iid", "shared", "distributed"]):
        expected = sum(int(max(v) == 2) * p for v, p in zip(SLOTS, WEIGHTS[i], strict=True)) / TOTAL
        assert result[k][0, -1] == pytest.approx(expected)
        np.testing.assert_allclose(result[k][:, :8], result["A"][:, :8])
    assert result["A"][0, -1] != result["B"][0, -1]
    np.testing.assert_allclose(
        result["blind_random"][:, :8], (result["unaided"][:, :8] + 2 * result["A"][:, :8]) / 3
    )


def test_routing_polytope_and_both_symmetry_claims():
    laws = np.asarray(vertices())
    assert laws.shape == (66, 27)
    assert np.linalg.matrix_rank(MARGINS) == 19
    assert np.allclose(laws @ MARGINS.T, 18 * TARGET)
    assert (np.count_nonzero(laws, axis=1) == 9).sum() == 12
    assert np.all(np.sort(laws.sum(1)) == 18)
    # Forbidding any all-shared panel forces a mixture of the two cycles.
    keep = (laws[:, [0, 13, 26]] == 0).all(1)
    assert set(map(tuple, laws[keep])) == set(map(tuple, WEIGHTS[2:4] // 3))
    rng = np.random.default_rng(160)
    for _ in range(6):
        c = rng.random(27)
        assert extreme(c) == pytest.approx((laws @ c).min() / 18)
    # Verify the entire common-slot permutation hull, not just one example.
    from itertools import permutations

    transforms = [np.asarray(p)[SLOTS] @ [9, 3, 1] for p in permutations(range(3))]
    avg = np.mean(laws[:, transforms], axis=1)
    alpha = 3 * avg[:, [0, 13, 26]].sum(1) / 18
    expected = alpha[:, None] * WEIGHTS[A] + (1 - alpha[:, None]) * WEIGHTS[B]
    np.testing.assert_allclose(avg * 3, expected)


def test_math_referee_extensions():
    g = tables()
    delta = counts()[:, A] - counts()[:, B]
    a, b = counts()[:, A], counts()[:, B]
    both = (a[:, U] > 0) & (b[:, U] > 0)
    sign = a[:, W] * b[:, U] - b[:, W] * a[:, U]
    assert both.sum() == 8534 and (sign[both] * delta[both, C] >= 0).all()
    np.testing.assert_array_equal(
        np.stack([delta.min(0), delta.max(0)])[:, :5],
        3 * np.array([[-4, -4, -2, -3, -2], [5, 5, 2, 4, 2]]),
    )
    assert set(np.unique(delta[:, C] - 2 * delta[:, W])) <= set(range(-15, 22, 3))
    v = g[:, np.arange(3), SLOTS]
    h = (v == 2).sum(-1)
    diff = WEIGHTS[A] - WEIGHTS[B]
    for k, tag in [(0, E), (1, C)]:
        right = (v == k).sum(-1)
        unanimous = (right == 3) @ diff
        hh = ((right == 2) & (h == 1)) @ diff
        assert np.array_equal(delta[:, tag], -2 * unanimous - hh)
        assert np.abs(hh).max() == TOTAL // 3
        for q in (0.0, 0.1, 1 / 3):
            for p in (q, (q + 1 / 3) / 2, 1 / 3):
                difference = (1 - p) * unanimous + p * delta[:, tag] + q * hh
                assert np.max(np.abs(difference)) / TOTAL == pytest.approx((1 - 3 * q) / 9)
    # Fair independent cells make a positive unsigned effect under the null.
    z, p = repeated_law()
    z_bad, p_bad = repeated_law(same_draw=True)
    assert z @ p == pytest.approx(0.0)
    assert z_bad @ p_bad == pytest.approx(1 / 96)
    z1, p1 = repeated_law(rms=0.01)
    assert z1 @ p1 == pytest.approx(0.0001)
    z2, p2 = repeated_law(fail=0.2)
    assert z2 @ p2 == pytest.approx(0.0)
    assert sizing(1 / 81) == 96900


def test_constant_loss_segments():
    fixed = {"one": ([0.1], [0.3], 0.0), "two": ([0], [1], 0.0), "three": ([0.2], [0.3], 0.0)}
    s = segments(fixed, list(fixed), None)
    assert [row[0] for row in s] == ["two", "one"]
    assert s[0][-1] == pytest.approx(1 / 7)
