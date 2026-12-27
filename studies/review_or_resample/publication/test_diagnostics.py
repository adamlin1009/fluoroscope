"""Fictitious validation with coupled draws, a tied quota and a missing chain."""

import copy
import json

import numpy as np
import pytest

from studies.review_value.evaluation import analyze
from studies.review_value.tests.test_evaluation import invalidate, sample

from .diagnostics import extra, top_tenth, tally, effects


def test_bridge():
    rows = [
        x
        for c, n in zip(
            ("semtab", "ruletaker", "boolq", "scitail", "stints"),
            (11, 16, 7, 30, 4),
            strict=True,
        )
        for x in sample(c, n)
    ]
    invalidate(rows[0], 1)
    truth = analyze(rows, reps=270)
    actual = extra(list(reversed(rows)), truth)
    for w in ("value", "risk"):
        s = actual["boundary"]["semtab"][w]
        assert s["above"] + s["at"] * s["fraction"] == pytest.approx(s["eligible"] * 0.1)
    assert "private-" not in json.dumps(actual)
    assert actual["equal_task_pp"]["review"] == pytest.approx(truth["primary_pp"])
    for target in ("sample6", "blind"):
        out = actual["equal_task_pp"]
        assert out["review_minus_" + target][0] == pytest.approx(out["review"][0] - out[target][0])
    changed = copy.deepcopy(truth)
    changed["macro"]["new"]["olmo"]["actions_10_pp"]["sample6_value_minus_risk"][1] += 0.01
    with pytest.raises(AssertionError):
        extra(rows, changed)


def test_exact_quota_and_empty():
    x = np.r_[np.ones(3), np.zeros(7)]
    g = np.stack([x, 1 - x, x * 3], axis=1)
    freq = np.array([[1] * 10, [0, 0, 0, 4, 6, 0, 0, 0, 0, 0]])
    a, s = top_tenth(x, x >= 0, freq, g)
    assert s == dict(eligible=10, distinct=2, above=0, at=3, fraction=1 / 3, exact_edge=False)
    np.testing.assert_allclose(a, [[0.1, 0, 0.3], [0, 0.1, 0]])
    a, s = top_tenth(x, x < 0, freq, g)
    assert s["eligible"] == 0 and not np.any(a)
    _, t = top_tenth(np.arange(10), x >= 0, freq, g)
    assert t["exact_edge"] and t["at"] == 1


def test_missing_and_ties():
    assert tally([1, None, 1], 1) == 0
    assert tally([1, 1, 0, 0, 1, 0], 0) == 0.5
    assert effects({"label": 1, "drafts": [None, 1, 1]}) == [0.0] * 3
    r = dict(
        drafts=[1, 1, 0, 0, 0, 1],
        reads=[[1, 1, 1], [None, 1, 1], [1, 1, 1]],
        blind=[0, 0, 0],
        label=1,
    )
    assert effects(r) == pytest.approx([-1 / 3, -0.5, -1])
