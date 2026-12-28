"""Safety, logical sign certificates, resource matches and withheld cells."""

from itertools import combinations, product

import numpy as np
import pytest

from studies.escalation_audit.bank import Bank
from studies.escalation_audit.completion import arm_list
from studies.escalation_audit.feedback import NEW, OLD
from studies.escalation_audit.protection import (
    certificates,
    complete,
    gains_probability,
    harm_and_bounds,
    safety,
)
from studies.escalation_audit.reviews.minimax_referee import states
from studies.escalation_audit.safety import parts, verify_risk, weighted
from studies.escalation_audit.veto import (
    certify,
    minimal,
    prices,
    profile,
    simulate_arm,
    trigger_rate,
    upper_partial,
)


@pytest.fixture(scope="module")
def bank():
    values = np.array(list(states()))
    return Bank(
        "synthetic",
        "turnover",
        values,
        np.zeros(len(values), int),
        np.arange(len(values)) // 2,
        7,
    )


def test_harm_certificate_and_observable_sd(bank):
    assert verify_risk(states()) == [0, 0, 4]
    for row in safety(bank):
        assert row["extra_wrong"] <= row["bound_joint"] + 1e-12
        assert row["bound_joint"] <= row["bound_marginal"] + 1e-12
        assert row["bound_joint"] <= row["bound_live"] + 1e-12
        assert row["extra_calls"] <= 3 * row["review"] + 1e-12
    vals = {row["metric"]: row["estimate"] for row in harm_and_bounds(bank, 170)}
    assert vals["neither"] <= 0 and vals["one"] <= 0 and vals["both"] >= 0
    assert vals["neither"] + vals["one"] + vals["both"] == pytest.approx(vals["net"])


def test_harm_witness():
    # All role positions independent and uniform on each side. Every mixed
    # triple releases wrong in exactly two of nine cases. Endpoints never do.
    u = [[int(i != j) for i in range(3)] for j in range(3)]
    v = np.array([x + y for x in u for y in u])
    b = Bank("synthetic", "turnover", v, np.zeros(9, int), np.arange(9), 2)
    assert not b.wrong(OLD).any() and not b.wrong(NEW).any()
    for a in arm_list(1)[0]:
        assert b.wrong(a).sum() == 2
    for row in safety(b):
        assert row["extra_wrong"] == pytest.approx(2 * row["mixed_mass"] / 9)
        assert row["extra_wrong"] == pytest.approx(row["bound_live"])


def test_no_post_release_calls_and_correct_q(bank):
    def fail(_):
        raise AssertionError("unavailable")

    for a in combinations(range(6), 3):
        assert parts(a, (5, 5, 5), -1, fail) == (0, 0, 0)
        with pytest.raises(ValueError, match="unmasked"):
            parts(a, (5, 5, 5), 5, fail)
        with pytest.raises(ValueError, match="missing"):
            parts(a, (5, -1, 5), -1, fail)
        x, c = complete(bank, a)
        assert not c[~bank.emit(a).handoff].any()
        h = bank.emit(a).handoff
        d = bank.change()
        np.testing.assert_array_equal(x[0], d * h)
        arms, p = arm_list(0.1)
        prob = p @ np.array([bank.actions(arm) < 0 for arm in arms])
        target = np.divide(h * d, prob, out=np.zeros_like(d), where=prob > 0)
        np.testing.assert_allclose(weighted(x, 0.1), target)


def test_batch_certification():
    # Two unequal groups with k=2,1. The first alone is sufficient in this example.
    assert gains_probability(-1, [2, 1], 0.1) == pytest.approx(0.1)
    assert gains_probability(-2, [2, 1], 0.1) == pytest.approx(0.01)
    assert gains_probability(1, [2, 1], 0.1) == 1.0
    assert gains_probability(-3, [2, 1], 0.9) == 0.0


def test_veto_inclusion_and_cost(bank):
    for r in (1, 2, 3):
        for k in range(4):
            p = np.mean(
                [int(any(i < k for i in arm)) for arm in combinations(range(3), r)]
            )
            assert p == pytest.approx(trigger_rate(k, r))
        for t in (0.1, 1.0):
            row = profile(bank, r, t)
            assert row["added_reviews"] == pytest.approx(
                row["prevented"] + row["correct_lost"]
            )
            assert row["calls"] <= 6 + 1e-10
            assert row["routine"] == pytest.approx(
                row["old_handoff"] + row["added_reviews"]
            )
    assert profile(bank, 3)["assignment_sd"] == pytest.approx(0)
    res = list(prices(bank))
    for r in res:
        if r["match"] != "self" and r["feasible"]:
            f = next(
                s
                for s in res
                if s["comparison"] == r["comparison"] and s["match"] == "self"
            )
            assert r[r["match"]] == pytest.approx(f[r["match"]])


def test_veto_hidden_labels_and_unqueried_votes(bank):
    for r in (1, 2, 3):
        a = NEW[:r]
        result = simulate_arm(bank, a, 1.0, r)
        release = result[:, 3] == 0
        assert release.any()
        votes = bank.votes.copy()
        votes[release, 3 + r :] = -1
        y = bank.truth.copy()
        y[release] = 1
        changed = Bank(bank.task, bank.roster, votes, y, bank.group, 7)
        np.testing.assert_array_equal(result, simulate_arm(changed, a, 1.0, r))
        assert not result[release, 0].any()
        assert not result[release, 2].any()
        with pytest.raises(ValueError):
            upper_partial(bank.actions(OLD), votes[:, a], y)


def test_exact_group_certificate_against_every_schedule():
    votes = np.array(
        [[1, 1, 1, 0, 1, 1], [1, 1, 1, 1, 0, 1], [1, 1, 1, 0, 0, 1], [0, 1, 0, 1, 1, 1]]
    )
    b = Bank(
        "synthetic", "turnover", votes, np.zeros(4, int), np.array([0, 0, 1, 2]), 2
    )
    assert b.change().sum() == -2
    for result in certify(b):
        r = result["r"]
        signs = []
        for allocation in product(list(combinations(NEW, r)), repeat=b.g):
            x = b.actions(OLD)
            seen = [
                x[i] < 0 or any(votes[i, k] != x[i] for k in allocation[g])
                for i, g in enumerate(b.group)
            ]
            signs.append(b.change()[seen].sum() < 0)
        assert result["choose_new"] == pytest.approx(np.mean(signs))
        assert result["choose_old"] == 0
    for sparse, full in zip(minimal(b), certify(b), strict=True):
        assert sparse["p_certifies_new"] <= full["choose_new"] + 1e-10
    for r in certificates(b):
        assert r["wrong"] == 0
        if r["rate"] == 1.0:
            assert r["correct"] == 1.0


def test_pair_order_and_surrogate_calls(bank):
    from studies.escalation_audit.safety import pair_excess
    from studies.escalation_audit.x1_cost import account

    for arm in arm_list(0.5)[0]:
        x = pair_excess(bank.emit(arm), 0.5)
        y = pair_excess(bank.emit(arm[::-1]), 0.5)
        np.testing.assert_allclose(x, y)
    z = Bank("synthetic", "archive", bank.votes[:, :4], bank.truth, bank.group, 7)
    # In every chain one prompt token, one response token and one second.
    rows = {r["policy"]: r for r in account(z, np.ones((bank.n, 4, 6)))}
    raw, other, paired = (rows[n] for n in ("common", "common_finish", "common_pair"))
    assert raw["latency_sum"] == z.n
    assert other["latency_sum"] == z.n + other["deferred_calls"]
    assert other["labels"] == raw["labels"]
    assert other["calls"] == raw["calls"] + other["deferred_calls"]
    assert paired["tokens"] == 8 * z.n
    assert paired["calls"] == 4 * z.n
