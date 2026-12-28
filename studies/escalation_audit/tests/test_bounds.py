"""Independent enumeration of complete synthetic worlds and their observed logs."""

from itertools import combinations_with_replacement, product

import numpy as np
import pytest
from scipy.optimize import linprog

from studies.escalation_audit.bounds import sharp_bounds, sharp_bounds_from_masses


def _world_bounds(k, n):
    # Each item has a truth, old action and new action. A handoff (-1) can
    # always be realized by three invalid ballots. Every release is unanimous.
    states = product(range(k), range(-1, k), range(-1, k))
    free, fixed = {}, {}
    for world in combinations_with_replacement(states, n):
        u0, h0, u1, h1, p = ([0] * k for _ in range(5))
        diff = 0
        for y, old, new in world:
            p[y] += 1
            if old < 0:
                h0[y] += 1
            else:
                u0[old] += 1
                diff -= old != y
            if new < 0:
                h1[y] += 1
            else:
                u1[new] += 1
                diff += new != y
        observed = tuple(map(tuple, (u0, h0, u1, h1)))
        for table, key in ((free, observed), (fixed, (*observed, tuple(p)))):
            lo, hi = table.get(key, (diff, diff))
            table[key] = min(lo, diff), max(hi, diff)
    return free, fixed


@pytest.mark.parametrize(("k", "n"), [(1, 2), (2, 4), (3, 3), (4, 2)])
def test_exact_extremes_over_every_observational_equivalence_class(k, n):
    free, fixed = _world_bounds(k, n)
    for table in (free, fixed):
        for key, endpoints in table.items():
            vectors = np.array(key) / n
            prior = vectors[4] if len(key) == 5 else None
            got = sharp_bounds_from_masses(*vectors[:4], prior=prior)
            assert got == pytest.approx(np.array(endpoints) / n, abs=1e-12)
            assert got[0] <= got[1]
            if endpoints[0] <= 0 <= endpoints[1]:
                assert got[0] <= 0 <= got[1]


def test_continuous_masses_against_full_transport_linear_program():
    rng = np.random.default_rng(72019)
    for k, sparsity in product((2, 3, 5, 8), (0.0, 0.6)):
        p = rng.dirichlet(np.ones(k))
        arms = []
        for _ in range(2):
            channel = rng.random((k + 1, k))
            channel[rng.random(channel.shape) < sparsity] = 0
            channel[-1, channel.sum(axis=0) == 0] = 1
            joint = channel * (p / channel.sum(axis=0))
            arms.append((joint[:-1].sum(axis=1), joint[-1]))
        (u0, h0), (u1, h1) = arms
        # Variables are the two flattened k by k release-truth tables.
        rows = np.kron(np.eye(k), np.ones((1, k)))
        cols = np.tile(np.eye(k), (1, k))
        zero = np.zeros_like(rows)
        eq = np.block([[rows, zero], [zero, rows], [cols, -cols]])
        rhs = np.concatenate((u0, u1, h1 - h0))
        wrong = (1 - np.eye(k)).ravel()
        cost = np.concatenate((-wrong, wrong))
        for prior in (None, p):
            if prior is not None:
                eq = np.vstack((eq, np.hstack((cols, zero))))
                rhs = np.concatenate((rhs, p - h0))
            expected = []
            for sign in (1, -1):
                result = linprog(sign * cost, A_eq=eq, b_eq=rhs)
                assert result.success
                expected.append(sign * result.fun)
            got = sharp_bounds_from_masses(u0, h0, u1, h1, prior=prior)
            assert got == pytest.approx(expected, abs=1e-10)


def _votes(actions):
    return np.repeat(np.array(actions)[:, None], 3, axis=1)


def test_identical_logs_hide_opposite_signs_even_with_known_prevalence():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    correct = _votes(y)
    wrong = _votes(1 - y)
    for votes in (correct, wrong):
        votes[0] = [-1, -1, -1]
        votes[1] = [1, 0, 1]
    for old, new in ((correct, wrong), (wrong, correct)):
        assert sharp_bounds(old, new, y, 2) == (-0.8, 0.8)
        assert sharp_bounds(old, new, y, prior=[0.5, 0.5]) == pytest.approx((-0.8, 0.8))


def test_handoffs_alone_can_force_a_sign_and_prior_can_shrink_interval():
    old = _votes([-1] * 7 + [0] * 3)
    new = _votes([-1] * 2 + [1] * 8)
    y = np.array([0] * 9 + [1])
    # Both a single invalid ballot and a disagreement must trigger review.
    old[0] = [-1, 1, 1]
    new[1] = [0, 1, 0]
    assert sharp_bounds(old, new, y) == (0.2, 0.8)
    assert sharp_bounds(new, old, y) == (-0.8, -0.2)
    assert sharp_bounds(old, new, y, 2, prior=[0.9, 0.1]) == pytest.approx((0.6, 0.6))
    # Both panels release on the final three items. Even the set of classes
    # may not be inferred by reading their hidden truth.
    y[-3:] = [1, 2**40, -1]
    assert sharp_bounds(old, new, y, 2) == (0.2, 0.8)
    assert sharp_bounds(old, new, y, prior=[0.9, 0.1]) == pytest.approx((0.6, 0.6))


def test_independent_marginals_discard_pairing_and_one_arm_only_labels():
    old = _votes([-1, -1, 0, 1])
    new = _votes([0, 1, -1, -1])
    y = np.array([0, 1, 0, 1])
    # The same arm summaries admit other release pairings, including changes
    # on the rows where the other arm alone would have revealed the truth.
    for alt in (new, new[[1, 0, 2, 3]], new[::-1]):
        assert sharp_bounds(old, alt, y) == (-0.5, 0.5)


def test_unused_classes_and_sparse_answer_codes():
    k = 10**9
    old = _votes([0, k - 1, 0])
    new = _votes([k - 1, 0, k - 1])
    y = np.array([0, 1, k - 1])
    assert sharp_bounds(old, new, y, k) == (-1, 1)
    assert sharp_bounds(old, new, y) == (-1, 1)
    many = _votes(np.arange(30_000))
    assert sharp_bounds(many, many, many[:, 0]) == (-1, 1)
    large = np.array([[2**63] * 3], dtype=np.uint64)
    adjacent = np.array([[2**63 - 1] * 3], dtype=np.int64)
    assert sharp_bounds(large, adjacent, [0]) == (-1, 1)


def test_incompatible_masses_are_rejected():
    with pytest.raises(ValueError, match="common truth"):
        sharp_bounds_from_masses([0, 0.4], [0.6, 0], [0.4, 0], [0, 0.6])
    with pytest.raises(ValueError, match="supplied prior"):
        sharp_bounds_from_masses([0, 0.4], [0.6, 0], [1, 0], [0, 0], prior=[0.5, 0.5])
    with pytest.raises(ValueError, match="sum to one"):
        sharp_bounds_from_masses([0.5], [0.25], [1], [0])
    with pytest.raises(ValueError, match="finite"):
        sharp_bounds_from_masses([np.nan], [0], [1], [0])
    with pytest.raises(ValueError, match="same answer"):
        sharp_bounds_from_masses([1], [0, 0], [1], [0])


def test_vote_validation():
    votes = _votes([0])
    with pytest.raises(ValueError, match="3 integer"):
        sharp_bounds(votes[:, :2], votes, [0])
    with pytest.raises(ValueError, match="invalid"):
        sharp_bounds(_votes([-2]), votes, [0])
    with pytest.raises(ValueError, match="truth codes"):
        sharp_bounds(votes, _votes([-1]), [-1])
    with pytest.raises(ValueError, match="positive integer"):
        sharp_bounds(votes, votes, [0], 0)
    with pytest.raises(ValueError, match="length"):
        sharp_bounds(votes, votes, [0], 2, prior=[1.0])
