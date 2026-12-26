"""Independent finite examples for the sampling and identification analysis."""

from itertools import permutations, product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def audit():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import vote_audit

        yield vote_audit


@pytest.mark.parametrize("m", range(3, 10))
def test_count_all_triples(audit, m):
    votes = np.arange(m)[None, :] < np.arange(m + 1)[:, None]
    a = audit.design(votes)
    for j, row in enumerate(votes.astype(int)):
        gains = []
        for h, i, k in permutations(range(m), 3):
            majority = int(row[h] + row[i] + row[k] >= 2)
            gains.append(majority - row[h])
        assert a.change[j] == pytest.approx(np.mean(gains))
        assert a.override[j] == pytest.approx(np.abs(gains).mean())
    assert (
        a.mass < a.override.mean()
        if m > 3
        else a.mass == pytest.approx(a.override.mean())
    )
    assert np.allclose(a.change, -audit.design(~votes).change)
    moments = audit.second_moments(a)
    for label in ("uniform", "overrides", "net"):
        prob = a.weights(label)
        keep = prob > 0
        assert np.all(a.change[~keep] == 0)
        assert prob.sum() == pytest.approx(1)
        estimate = a.change[keep] / (len(votes) * prob[keep])
        assert prob[keep] @ (estimate**2) == pytest.approx(moments[label])
    assert min(moments.values()) == pytest.approx(moments["net"])


def test_zero_and_tied(audit):
    a = audit.design([[1, 1, 1, 1], [0, 0, 1, 1]])
    assert a.mass == 0 < a.override.mean()
    assert audit.accuracy_range(a, 0.25) == (0.0, 0.0)
    assert audit.constrained(a, 0.75) == pytest.approx((0.0, 0.0))
    assert audit.score(a, audit.sample(a, 20, 1), []) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="impossible"):
        audit.accuracy_range(a, 0.9)
    with pytest.raises(ValueError, match="impossible"):
        audit.constrained(a, 0.1)


def test_extrema_by_enumerating(audit):
    # At most one non-binary coordinate at a vertex with one equality.
    votes = np.array([[1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0], [1, 0, 1, 0]])
    a = audit.design(votes)
    w = 2 * votes.mean(axis=1) - 1
    for q in (0.25, 0.45, 0.5, 0.65, 0.75):
        feasible = []
        for j in np.flatnonzero(w):
            for signs in product((-1.0, 1.0), repeat=len(w)):
                z = np.array(signs)
                z[j] += ((2 * q - 1) * len(w) - w @ z) / w[j]
                if abs(z[j]) <= 1:
                    feasible.append(z @ a.change / len(w))
        gold = min(feasible), max(feasible)
        assert audit.accuracy_range(a, q) == pytest.approx(gold)
        assert audit.constrained(a, q) == pytest.approx(gold)
        assert audit.constrained(audit.design(1 - votes), q) == pytest.approx(gold)


def test_model_constraints_and_tolerances(audit):
    v = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    q = (v == np.array([1, 1, 0])[:, None]).mean(axis=0)
    a = audit.design(v)
    target = -1 / 9
    assert audit.constrained(a, q) == pytest.approx([target] * 2)
    # Model three is wrong on every row. Allowing 1% accuracy moves at most
    # .01 of the label mass, switching a contribution of size 1/3 either way.
    assert audit.constrained(a, q, 0.01) == pytest.approx(
        [target - 0.02 / 3, target + 0.02 / 3]
    )
    assert audit.constrained(a, q, 1) == pytest.approx([-1 / 3, 1 / 3])
    with pytest.raises(ValueError, match="impossible"):
        audit.constrained(a, [1.0, 1.0, 1.0])
    for arg in ([1], -0.1, [0.3, 0.6], [1.0, 1.0, np.nan]):
        with pytest.raises(ValueError, match="Invalid"):
            audit.constrained(a, arg)
    assert audit.constrained(audit.design(1 - v), q) == pytest.approx([target] * 2)


@pytest.mark.parametrize(
    "v", [[], [[]], [[0.0, 0.0, np.nan]], [[1.0, 0.0, 0.5]], [[1, 0]]]
)
def test_bad_votes(audit, v):
    with pytest.raises(ValueError, match="complete binary"):
        audit.design(v)


def test_answered_sample(audit):
    a = audit.design([[1, 1, 1], [0, 1, 0], [0, 1, 1]])
    ids = audit.sample(a, 25, 123)
    assert set(ids) == {1, 2}
    assert np.array_equal(ids, audit.sample(a, 25, 123))
    pos = ids == 2
    observed, lo, hi = audit.score(a, ids, pos)
    assert observed == pytest.approx(2 / 9)
    assert hi == pytest.approx(observed)
    assert lo == pytest.approx((2 * (0.025 ** (1 / 25)) - 1) * 2 / 9)
    assert audit.score(a, ids, ~pos) == pytest.approx([-observed, -hi, -lo])
    for keys, y in [
        ([0], [1]),
        ([1, 1], [1, 0]),
        ([1], [2]),
        ([1, 2], [1]),
        ([-1], [0]),
    ]:
        with pytest.raises(ValueError):
            audit.score(a, keys, y)


def test_planning_matches_sampling_distribution(audit):
    import replay_vote_audit as replay
    from scipy.stats import binom

    v = [[1, 0, 0, 0], [1, 0, 0, 1], [1, 1, 1, 1], [0, 1, 1, 1]]
    a = audit.design(v)
    for gain in (0.0625, -0.0625):
        plans = list(replay.budgets(a, gain))
        assert len(plans) == 4 * len(replay.BUDGETS)
        for r in plans:
            n = r["draws"]
            if r["design"] == "net":
                assert r["expected_distinct"] == pytest.approx(2 * (1 - 0.5**n))
                assert r["positive_probability"] == pytest.approx(0.5 + 4 * gain)
            if r["design"] in ("event", "net"):
                k = r["threshold"]
                assert binom.sf(k - 1, n, 0.5) <= 0.025 < binom.sf(k - 2, n, 0.5)
                p = max(r["positive_probability"], 1 - r["positive_probability"])
                assert binom.sf(k - 1, n, p) == pytest.approx(r["correct_sign_power"])
            else:
                assert r["correct_sign_power"] == ""
