"""EA1: observation boundaries, costs, observability and cluster randomization."""

import itertools
from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import binom

from studies.escalation_audit.bank import Bank, key, parse
from studies.escalation_audit.comparators import Paired, active_fit, category, expose
from studies.escalation_audit.design import learn, plans, split_integer
from studies.escalation_audit.exact import cutoff, exact_operating, sign_ci
from studies.escalation_audit.feedback import (
    EIGHT,
    LEAN,
    LEAN_P,
    TWENTY,
    Feedback,
    bit,
    lean_score,
    pair_features,
    signed_gate,
)
from studies.escalation_audit.frontier import certificate, parameters
from studies.escalation_audit.planning import config, tilt
from studies.escalation_audit.profiles import all_profiles, service
from studies.escalation_audit.randomization import (
    estimate,
    finite_variance,
    partial_replay,
    permuted_estimates,
)


def universe(classes=3):
    vals = np.array(list(itertools.product(range(-1, classes), repeat=6)))
    n = len(vals) * classes
    return Bank(
        "generated",
        "fixture",
        np.tile(vals, (classes, 1)),
        np.repeat(np.arange(classes), len(vals)),
        np.arange(n),
        classes,
    )


def test_all_multiclass_ternary_score_identities():
    b = universe(4)
    x = np.stack([bit(b.emit(a)) for a in EIGHT])
    z = np.stack([bit(b.emit(a), sparse=True) for a in EIGHT])
    y = np.stack([lean_score(b.emit(a)) for a in LEAN])
    np.testing.assert_array_equal(x.sum(axis=0), 6 * b.change())
    np.testing.assert_array_equal(z.sum(axis=0), 3 * b.change())
    np.testing.assert_allclose(LEAN_P @ y, b.change() / 2, atol=1e-14)
    for a in LEAN:
        s = b.emit(a)
        rounded = (
            sum(signed_gate(s, np.full(b.n, u)) for u in [0.125, 0.375, 0.625, 0.875])
            / 4
        )
        np.testing.assert_array_equal(rounded, lean_score(s))


def test_observable_amid_arbitrary_automatic_mutations():
    b = universe()
    rng = np.random.default_rng(1)
    for p in plans(config()).values():
        if p.name == "forced":
            continue
        for r in p.arms:
            s = b.emit(r)
            free = ~s.handoff
            y = b.truth.copy()
            y[free] = (y[free] + rng.integers(1, 3, free.sum())) % 3
            x = b.votes.copy()
            extra = sorted(set(range(6)) - set(r))
            x[:, extra] = rng.integers(-1, 3, (b.n, len(extra)))
            other = replace(b, votes=x, truth=y).emit(r)
            assert np.all(other.label[free] == -1)
            np.testing.assert_array_equal(p.score(s), p.score(other))
            if len(r) == 3 and r[0] // 3 == r[1] // 3:
                np.testing.assert_array_equal(pair_features(s), pair_features(other))
            with pytest.raises(ValueError):
                Feedback(r, s.votes, y)
            with pytest.raises(ValueError):
                Feedback(r, s.votes, np.full_like(y, -1))
    with pytest.raises(ValueError):
        Feedback((0, 0), np.zeros((2, 2), int), np.full(2, -1))
    with pytest.raises(ValueError):
        Feedback((0, 1), np.zeros((2, 2), int), np.full(2, -2))


def test_single_realized_partition_cannot_leak():
    b = universe()
    p = plans(config())["pairs_fit"]
    rng = np.random.default_rng(96)
    order = rng.permutation(b.n)
    blocks = np.array_split(order, len(p.arms))
    mutated = replace(b, truth=b.truth.copy(), votes=b.votes.copy())

    def trial(bank):
        return estimate(
            [
                (p.score(bank.emit(r, ix)), np.zeros(len(ix)))
                for r, ix in zip(p.arms, blocks, strict=True)
            ]
        )

    for r, ix in zip(p.arms, blocks, strict=True):
        free = ix[~b.emit(r, ix).handoff]
        mutated.truth[free] = (b.truth[free] + 1) % 3
        for j in set(range(6)) - set(r):
            mutated.votes[ix, j] = -1
    assert np.any(b.change() != mutated.change())
    assert trial(b) == trial(mutated)


def test_features_cancel_for_every_class_parameter():
    b = universe()
    z = sum(
        pair_features(b.emit(a)) / (1 if i < 2 else 9) for i, a in enumerate(TWENTY)
    )
    np.testing.assert_allclose(z[:, 0], b.change(), atol=1e-12)
    np.testing.assert_allclose(z[:, 1:], 0, atol=1e-12)
    out = all_profiles(b, config())
    for k, p in out.items():
        p.verify(b)
        v = p.resources()
        assert v["analytic"] <= v["labels"] + 1e-12
        assert v["labels"] == pytest.approx(v["routine"] + v["extra"])
        if p.access in ("service", "shared"):
            assert v["extra"] == 0 and v["calls"] <= 3 + 1e-12
        if k == "forced":
            assert v["calls"] == pytest.approx(2.25)
            assert v["labels"] >= 0.75
    assert out["common_pair"].resources()["calls"] == 5
    assert out["paired"].resources()["calls"] == 6
    np.testing.assert_allclose(out["union"].value.sum(0), out["shadow"].value.sum(0))
    np.testing.assert_allclose(out["union"].radius.sum(0), out["shadow"].radius.sum(0))


def test_bounds_and_multiclass_disagreement():
    a = np.array([0, 0, 1, 1, -1, -1])
    b = np.array([1, 2, -1, 1, 0, -1])
    y = np.array([2, 0, 0, 0, 2, 1])
    h = category(a, b)
    assert list(h) == [3, 3, 1, 0, 2, 0]
    obs = Paired(a, b, expose(y, h != 0), h != 0)
    assert list(obs.value()) == [0, 1, -1, 0, 1, 0]
    with pytest.raises(ValueError):
        Paired(a, b, y, h != 0)
    with pytest.raises(ValueError):
        obs.active([0, 0.2, 0.2, 0], [0, 0, 0, 0])


def test_cluster_fpc_and_trial_interface():
    b = universe(2)
    b = replace(b, group=np.arange(b.n) // 2)
    p = plans(config())["bridge"]
    x = service(b, p)
    np.testing.assert_allclose(b.scaled(x.value.T).sum(1), b.scaled(b.change()))
    # Exact census of 3 arms with shared input correlation and two unused.
    values = np.array(
        [
            [1, 2, 4, 5, -1, 1, 2, 0],
            [3, 1, -4, 0, 0, 2, 2, 0],
            [6, 1, 2, 3, 4, -3, 2, 2.0],
        ]
    )
    order = np.array(list(itertools.permutations(range(8), 6)))
    counts = np.array([2] * 3)
    rad = np.zeros_like(values)
    sample = permuted_estimates(order, values, rad, counts)
    assert np.var(sample[:, 0]) == pytest.approx(finite_variance(values, counts))
    for ix, t in zip(order[:50], sample[:50], strict=True):
        blocks = [
            (v[ii], np.zeros(2)) for v, ii in zip(values, ix.reshape(3, 2), strict=True)
        ]
        assert tuple(t) == pytest.approx(estimate(blocks))
    with pytest.raises(ValueError):
        split_integer(5, [1 / 3] * 3)
    rr, ll = partial_replay(b, all_profiles(b, config()), 5, 50)
    assert len(rr) == len(ll) > 20
    for row, cost in zip(rr, ll, strict=True):
        assert row["wrong"] + row["decisive"] + row["undecided"] == pytest.approx(1.0)
        if row["budget"] == "three":
            assert cost["calls"] <= 3 * b.n + 1e-8


def test_fit_guard():
    b = universe(2)
    with pytest.raises(ValueError):
        active_fit([b, b])
    with pytest.raises(ValueError):
        learn([b, b])
    with pytest.raises(ValueError):
        tilt(np.array([1.0, 1.0]), 0.0)


def test_data_boundaries():
    assert parse("strategyqa", "No") == 0
    assert parse("mmlu", " D ") == 3
    assert parse("mmlu", "not sure") is None
    assert parse("jigsaw", ".5", truth=True) == 1
    assert parse("jigsaw", ".5", truth=True, strict=True) == 0
    assert parse("gqa", " Neon  GREEN ") == "neon green"
    assert parse("gsm8k", "... #### 1,000.000", truth=True) == 1000
    for t in ("NaN", "1,5", "—", "3/4", "4 kg", "inf"):
        assert parse("svamp", t) is None
    assert key("mmlu", "{'answer':4,'question':'Q','choices':array([3])}") == ("q", "q")
    assert key("gqa", "{'question': 'Q', 'image_id': 77}")[1] == "77"
    assert (
        key("svamp", "Paul won 15 games. How many more?")[1]
        == key("svamp", "Belle won 12 games. How many fewer?")[1]
    )


def test_frontier_certificate():
    from studies.escalation_audit.reviews.sparse_referee import (
        certificate as independent,
    )

    v = []
    for h in (0.001, 0.05, 0.2, 15 / 47, 0.33, 0.34, 0.4, 0.5, 0.75, 5 / 6, 1.0):
        c = certificate(h)
        v.append(c["coefficient"])
        if h <= 15 / 47:
            assert independent(h)["V"] == pytest.approx(c["coefficient"])
    assert min(np.diff(v)) >= -1e-10 and v[-1] == pytest.approx(16 / 9)
    assert (
        min(np.diff([parameters(h)["coefficient"] for h in np.arange(1, 1001) / 1000]))
        >= -1e-10
    )


def test_exact_decision_boundaries():
    c, w, u = exact_operating(139670, 0.01, 1.0, "eight")
    assert c == pytest.approx(0.800000036191)
    assert c + w + u == pytest.approx(1.0)
    assert exact_operating(140000, 0, 1.0, "eight")[1] < 0.05
    assert exact_operating(99, 0, 0, "lean") == (0.0, 0.0, 1.0)
    n = np.arange(200)
    k = cutoff(n, 0.049)
    assert np.all(binom.sf(k - 1, n, 0.5) < 0.049 / 2)
    assert np.all(binom.sf(k - 2, n, 0.5) >= 0.049 / 2)
    assert sign_ci([0] * 100, "lean")[1] < 0 < sign_ci([0] * 100, "lean")[2]
    # Complete enumeration at a short horizon.
    n = 8
    p = [0.2, 0.5, 0.3]
    prob = np.zeros(3)
    for k in range(n + 1):
        for j in range(n + 1 - k):
            obs = [-1] * k + [1] * j + [0] * (n - j - k)
            _, lo, hi = sign_ci(obs, "lean")
            idx = 0 if lo > 0 else 1 if hi < 0 else 2
            prob[idx] += binom.pmf(k, n, p[0]) * binom.pmf(j, n - k, p[2] / (1 - p[0]))
    np.testing.assert_allclose(prob, exact_operating(n, 0.2, 0.5, "lean"), atol=1e-12)


def test_rounding_and_rare_intervals():
    from studies.escalation_audit.randomization import allocations, budget_floor

    assert budget_floor(1319 * 3 / 3.0000000000000004) == 1319
    b = universe(2)
    z = all_profiles(b, config())
    for budget in allocations(b, z):
        if "three" in budget.tags and z[budget.name].resources()["calls"] <= 3 + 1e-10:
            assert budget.ns.sum() == b.g
    for kind in ("lean", "eight", "sparse8", "paired"):
        for s in (-1, 1):
            _, lo, hi = sign_ci([s] * 100, kind)
            assert -1 <= lo <= hi <= 1
