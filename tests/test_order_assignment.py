"""Compare the exact assignment formula to every three-judge response table."""

from itertools import product

import numpy as np
import pytest

from fluoroscope.order_assignment import (
    SCHEMES,
    assign,
    ballots,
    decomposition,
    majority,
    probability_correct,
    switch_cells,
)


def test_full_table_identity_and_unbiased_marginals():
    v = np.asarray(list(product([0, 1], repeat=6))).reshape(-1, 3, 2)
    p = majority(v)
    for row, table in enumerate(v.tolist()):
        all_orders = list(product([0, 1], repeat=3))
        predictions = {
            o: int(sum(t[j] for t, j in zip(table, o, strict=True)) >= 2)
            for o in all_orders
        }
        for col, sched in enumerate(SCHEMES):
            assert (
                p[row, col]
                == (predictions[tuple(sched)] + predictions[tuple(1 - sched)]) / 2
            )
        assert p[row].mean() == sum(predictions.values()) / 8
    assert np.all(ballots(v).mean(axis=2) == v.mean(axis=2)[:, None, :])
    active, _, _, oppose = switch_cells(v)
    assert active.sum() == 24
    assert np.array_equal(oppose.sum(axis=1), 2 * active)
    assert np.array_equal(np.ptp(p, axis=1), 0.5 * active)
    for truth in (0, 1):
        y = np.full(len(v), truth)
        a = probability_correct(p, y)
        assert np.array_equal(decomposition(v, y), a - a.mean(axis=1, keepdims=True))
    assert np.array_equal(majority(1 - v[:, :, ::-1]), 1 - p)
    assert np.array_equal(assign(v), [0.25] * 4)


def test_one_stable_member_can_help_or_hurt():
    # Both switchers always vote A. The first member sticks to candidate one.
    v = np.array([[[1, 1], [0, 1], [0, 1]]])
    w = assign(v)
    assert w.tolist() == [0, 0.5, 0.5, 0]
    assert (decomposition(v, [1]) @ w).item() == 0.25
    assert (decomposition(v, [0]) @ w).item() == -0.25
    # One always votes A, one always votes B. Shared order is now optimal.
    v[0, 2] = [1, 0]
    assert assign(v).tolist() == [0.5, 0, 0, 0.5]
    assert majority(v)[0, 0] == 1.0


def test_complement_symmetry_cannot_be_dropped():
    # An even-parity draw has fair marginals, but violates label symmetry.
    orders = [o for o in product([0, 1], repeat=3) if sum(o) % 2 == 0]
    assert (np.mean(orders, axis=0) == 0.5).all()
    assert np.mean([sum(o) >= 2 for o in orders]) == 0.75
    assert np.all(majority([[[0, 1]] * 3]) == 0.5)


@pytest.mark.parametrize(
    "v", [[], [[1, 0]], np.zeros((1, 2, 3)), np.full((1, 3, 2), -1)]
)
def test_malformed_votes(v):
    with pytest.raises(ValueError):
        assign(v)


def test_paired_bound_is_attained_and_can_cancel():
    from fluoroscope.order_assignment import paired_bound

    p = np.array([[0, 0], [1, 0], [0.25, 0.75], [0.4, 0.8]])
    q = np.array([[1, 1], [0.25, 0.25], [0.75, 0.25], [0.1, 0.5]])
    a, b, raw = paired_bound(p, q)
    observed = []
    for t in product([0, 1], repeat=len(p)):
        y = np.array([[x, 1 - x] for x in t])

        def acc(v, y=y):
            return np.where(y, v, 1 - v).mean()

        gain = acc(p) - acc(q)
        assert gain == pytest.approx(np.mean(a * (2 * np.array(t) - 1)))
        observed.append(gain)
    assert max(observed) == pytest.approx(b)
    assert min(observed) == pytest.approx(-b)
    assert b < raw
    assert paired_bound(p[:1], q[:1])[1:] == (0.0, 1.0)
    with pytest.raises(ValueError):
        paired_bound(p, q[:3])
    with pytest.raises(ValueError):
        paired_bound(p * np.nan, q)


def test_member_envelope_exhaustive_deterministic_and_mixture():
    from fluoroscope.order_assignment import best_member_bound

    rng = np.random.default_rng(261226)
    for n in (1, 3, 7):
        for _ in range(6):
            p = rng.integers(0, 5, (n, 2)) / 4
            s = rng.integers(0, 3, (n, 2, 3)) / 2
            r = best_member_bound(p, s)
            scores = []
            for hidden in product((0, 1), repeat=n):
                target = np.array([[x, 1 - x] for x in hidden])
                a = np.where(target, p, 1 - p).mean()
                b = np.where(target[:, :, None], s, 1 - s).mean(axis=(0, 1))
                scores.append(a - max(b))
            assert r["exact"] == pytest.approx(max(scores))
            assert r["exact"] <= r["relaxed"] + 1e-9
            assert r["relaxed"] <= r["nearest"] + 1e-9
            assert (r["mixture"] >= 0).all()
            assert r["mixture"].sum() == pytest.approx(1)
            assert np.isin(r["witness"], [-1, 1]).all()


def test_a_joint_upper_limit_can_be_stronger_than_any_single_comparison():
    from fluoroscope.order_assignment import best_member_bound

    # The coin matches a mixture of two opposed judges, one of which
    # necessarily scores 100% on this single pair of opposite targets.
    p = np.array([[0.5, 0.5]])
    members = np.array([[[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]]])
    r = best_member_bound(p, members)
    assert r["nearest"] == 0.5
    assert r["relaxed"] == 0
    assert r["exact"] == -0.5
    with pytest.raises(ValueError, match="grid"):
        best_member_bound(np.array([[0.2, 0.5]]), members)
