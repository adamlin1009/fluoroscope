"""Independent handoff completions and finite-population guardrails."""

from itertools import combinations, product

import numpy as np
import pytest

from studies.escalation_audit.bank import Bank
from studies.escalation_audit.completion import (
    FIXED,
    PARTITIONS,
    arm_list,
    check_completion,
    compare_four,
    complement,
    controls,
    exact_cost,
    exposure_bound,
    post,
    score_after_handoff,
    signed_observation,
)
from studies.escalation_audit.feedback import NEW, OLD, release
from studies.escalation_audit.group_sign import (
    anchor,
    decide,
    log_factors,
    simulate,
    targeted,
    witness,
)
from studies.escalation_audit.reviews import completion_referee as cr
from studies.escalation_audit.reviews.minimax_referee import states
from studies.escalation_audit.supplement import opportunity


def sample(v, *, group=None, roster="turnover"):
    x = np.array(v, int)
    return Bank(
        "synthetic",
        roster,
        x,
        np.zeros(len(v), int),
        np.arange(len(v)) if group is None else np.array(group),
        7,
    )


@pytest.fixture(scope="module")
def bank():
    return sample(list(states()))


def test_exact_law_and_price(bank):
    assert bank.n == 3263
    for shared in (False, True):
        z, c, h, _, arms = check_completion(bank, shared=shared)
        d = bank.change(bank.shared_new if shared else NEW)
        assert np.array_equal(z.mean(axis=0), d)
        assert np.array_equal((z != 0).mean(axis=0), abs(d) / 2)
        assert not z[~h].any() and not c[~h].any()
        assert c.min() == 0 and c.max() == (2 if shared else 3)
        assert len(arms) == (2 if shared else 36)
        x, _ = exact_cost(bank, shared)
        assert x["iid_coefficient"] == pytest.approx(2 * abs(d).mean() - d.mean() ** 2)
    for i in range(6):
        v = [1] * 6
        v[i] = 0
        x, _ = exact_cost(sample([v, [0] * 6]), random=False)
        assert x["rate_six"] >= 1 / 8  # affected item half this fixture


def test_no_key_or_post_decision_calls_on_releases():
    def fail(_):
        raise AssertionError("no query allowed")

    for role in [OLD, NEW, FIXED, complement(FIXED)]:
        assert signed_observation(role, (2, 2, 2), -1, fail) == 0
        with pytest.raises(ValueError, match="leak"):
            signed_observation(role, (2, 2, 2), 0, fail)
        with pytest.raises(ValueError, match="handoff"):
            signed_observation(role, (-1, -1, -1), -1, fail)
        with pytest.raises(ValueError):
            cr.four_score(role, (2, 2, 2), truth=0)
    arms, p = arm_list(0.5)
    with pytest.raises(ValueError):
        score_after_handoff(arms, p, np.ones((1, 6), int), np.array([-1]))
    with pytest.raises(ValueError):
        score_after_handoff(arms, p, np.zeros((1, 6), int), np.array([0]))


def test_parity_barrier_and_group_caveat():
    votes = np.array(list(product((0, 1), repeat=6)))
    odd = votes.sum(1) % 2 == 1
    for a in combinations(range(6), 5):
        x = votes[:, a]
        assert sorted(map(tuple, x[odd])) == sorted(map(tuple, x[~odd]))
    d = sample(votes).change()
    assert d[odd].sum() == d[~odd].sum() == 0
    assert (abs(d[odd]).sum(), abs(d[~odd]).sum()) == (8, 6)
    b = sample([[0, 1, 1, 1, 1, 1], [1, 1, 1, 0, 1, 1], [0] * 6], group=[0, 0, 1])
    assert not b.scaled(b.change()).any()
    assert exact_cost(b, random=False)[0]["assignment_sd"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("cap", [0.1, 1 / 3, 0.5, 9 / 17, 0.75, 1])
def test_exposure_and_weighting(bank, cap):
    r = exposure_bound(cap)
    assert r["coefficient"] >= cr.certificate(cap)[4] - 1e-10
    for fixed in [True, False]:
        arms, p = arm_list(cap, fixed=fixed)
        q = p @ np.array([release(bank.votes[:, a]) < 0 for a in arms])
        assert q[bank.change() != 0].min() == pytest.approx(min(cap, 0.5))
        row = post(bank, cap, fixed=fixed)
        assert row["expected_calls"] == pytest.approx(3 + 3 * row["review"])
        assert (
            row["iid_coefficient"] <= abs(bank.change()).mean() / min(cap, 0.5) + 1e-12
        )
    assert controls(bank, cap)["iid_coefficient"] <= cr.certificate(cap)[4]
    assert len(PARTITIONS) == 9


def test_single_extra_randomization_and_tight_bound(bank):
    # Checks the policy on every possible equality pattern, including invalids.
    row = compare_four(bank)
    assert row["expected_calls"] == pytest.approx(3 + row["review"])
    assert row["rate_six"] == 0
    # The symmetric null on the adversary's two types gives the tight raw coefficient.
    for word in ("000111", "011111"):
        b = sample([list(word), list(word[3:] + word[:3])])
        for f in (controls, compare_four):
            val = f(b)
            assert val["iid_coefficient"] == pytest.approx(cr.certificate()[4])
            assert val["assignment_sd"] ** 2 == pytest.approx(
                (val["iid_coefficient"] - 1) / 2
            )


def test_group_sign_under_composite_null():
    # Observed groups may have different expected values. Products still work.
    vals = np.array([[-1.0, -0.5, 0.25], [0.75, -0.125, 0.5]])
    assert abs(vals.sum() + 0.125) < 1e-12
    expected = []
    for ix in product([0, 1], repeat=3):
        xs = vals[list(ix), range(3)]
        expected.append(np.exp(log_factors(xs, 1).sum(1)))
    assert max(np.mean(expected, axis=0)) <= 1
    assert decide(np.ones(20), np.ones(20), 1) == 1
    assert decide(-np.ones(20), -np.ones(20), 1) == -1
    assert decide(-np.ones(20), np.ones(20), 1) == 0
    with pytest.raises(ValueError):
        decide([2], [2], 1)
    d = witness()
    assert d["normal_quota233"] == pytest.approx(0.2505353319057816)
    assert d["mixture_independent_half"] == 0.0
    assert max(d["expected_e_plus"], d["expected_e_minus"]) < 1


def test_targeted_observation_cost_and_ID(bank):
    d = bank.change()
    for name, p, lo, hi, bound, expense in targeted(bank):
        assert len(p) == len(lo) == len(hi)
        assert expense["calls"] in (3.0, 6.0)
        if "bound" not in name and "union" not in name:
            np.testing.assert_allclose(p @ lo, d)
            np.testing.assert_allclose(lo, hi)
        else:
            assert (p @ lo <= d).all() and (d <= p @ hi).all()
        x = simulate(bank, name, d, p, lo, hi, bound, 123, reps=12)
        assert x["correct"] + x["wrong"] + x["undecided"] == pytest.approx(1)
    a = anchor(bank)
    assert a["low"] <= d.mean() <= a["high"]
    assert a["adv_low"] <= a["anchor_low"] <= a["anchor_high"] <= a["adv_high"]
    both = sample([[1, 1, 1, 2, 2, 2], [0, 0, 0, 1, 1, 1], [0, 1, 0, 1, 1, 1]])
    c = opportunity(both)
    assert (c["known"], c["unknown"], c["best_order"], c["worst_order"]) == (1, 2, 1, 2)
