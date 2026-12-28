"""Independent enumeration of the two-common-role comparison, including failures."""

from itertools import product

import numpy as np
import pytest

from studies.escalation_audit.bank import Bank
from studies.escalation_audit.feedback import OLD, Feedback
from studies.escalation_audit.shared import OTHER, reference, statistics, work


def test_shared_all_masks():
    # All four-vote patterns and keys for a ternary alphabet plus invalids.
    rows = list(product(range(-1, 3), repeat=4))
    b = Bank(
        "toy",
        "archive",
        np.tile(rows, (3, 1)),
        np.repeat(np.arange(3), len(rows)),
        np.arange(3 * len(rows)) // 2,
        3,
    )
    stats = statistics(b)
    assert stats["original_sd"] > stats["agreement_sd"] > stats["complete_sd"]
    for arm in (OLD, OTHER):
        fb = b.emit(arm)
        # Flip every unused response and all sealed labels, without reusing log construction.
        y = b.truth.copy()
        y[~fb.handoff] = (y[~fb.handoff] + 1) % 3
        votes = b.votes.copy()
        votes[:, 3 if arm == OLD else 2] = -1
        altered = Bank("toy", "archive", votes, y, b.group, 3).emit(arm)
        np.testing.assert_array_equal(reference(fb), reference(altered))
    with pytest.raises(ValueError):
        reference(Feedback((0, 2, 3), np.array([[1, 1, 1]]), np.array([-1])))


@pytest.mark.parametrize("groups", [[0, 1, 1, 1, 2, 3], [0, 1, 1, 1, 2, 2]])
def test_coin_and_quota_by_enumeration(groups):
    choices = np.array(
        [
            [0, 1, 2, 0],
            [1, 1, 0, 1],
            [1, 1, -1, 0],
            [2, 2, 2, 0],
            [1, 1, 1, 1],
            [0, 0, 1, 2],
        ]
    )
    b = Bank(
        "fixture", "archive", choices, np.array([2, 0, 0, 0, 0, 0]), np.array(groups), 3
    )
    r = statistics(b)
    assert (r["nonzero"], r["dual_wrong_anchor"], r["calls_on_referral"]) == (2, 1, 2)
    assert r["agreement_ss"] - r["complete_ss"] == 12
    calls = list(work(b, np.ones((b.n, 4, 6))))
    np.testing.assert_array_equal([t["calls"] for t in calls], [17, 19, 22])
    np.testing.assert_array_equal([t["labels"] for t in calls], [4, 4, 2])
    # Arm terms on these hand-constructed rows in old and new respectively.
    score = {
        "original": [[1, 1, 1, 0, 0, 0], [-1, 0, -1, -1, 0, 0]],
        "agreement": [[0, 1, 1, 0, 0, 0], [0, 0, -1, -1, 0, 0]],
        "complete": [[0, 1, 0, 0, 0, 0], [0, 0, 0, -1, 0, 0]],
    }
    for key, (x, y) in score.items():
        coins, quotas = [], []
        for old in product((0, 1), repeat=b.g):
            k = sum(old)
            mask = np.array(old, dtype=bool)[b.group]
            o = np.sum(np.array(x)[mask])
            n = np.sum(np.array(y)[~mask])
            coins.append(2 * (o + n) / b.n)
            if k == (b.g + 1) // 2:
                quotas.append((o / k + n / (b.g - k)) * b.g / b.n)
        assert np.mean(coins) == pytest.approx(0)
        assert np.mean(quotas) == pytest.approx(0)
        assert np.std(coins) == pytest.approx(r[key + "_sd"])
        assert np.std(quotas) == pytest.approx(r[key + "_quota_sd"])


def test_fixed_quota_can_reverse_variance_order():
    # First case has one wrong release, second cannot release. In the second
    # case the shared voters split and exactly one of them is wrong.
    b = Bank(
        "two",
        "archive",
        np.array([[1, 1, 0, 1], [0, 1, 0, 1]]),
        np.zeros(2, dtype=int),
        np.arange(2),
        2,
    )
    r = statistics(b)
    assert r["original_sd"] > r["agreement_sd"]
    assert r["original_quota_sd"] == 0
    assert r["agreement_quota_sd"] == pytest.approx(0.5)


def test_even_completion_can_have_more_variance_with_fixed_quota():
    # Two items each in two groups. The first has two negative contrasts,
    # the second has one wrong shared pair with both endpoints referring.
    b = Bank(
        "groups",
        "archive",
        np.array([[1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]]),
        np.zeros(4, dtype=int),
        np.array([0, 0, 1, 1]),
        2,
    )
    r = statistics(b)
    assert r["agreement_sd"] > r["complete_sd"]
    assert r["agreement_quota_sd"] == 0
    assert r["complete_quota_sd"] == pytest.approx(0.5)
