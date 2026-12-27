import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from studies.draft_visibility.transitions import features, flows, panel_totals, ROUTES
from studies.draft_visibility.retrospective import averages, label_stress, summary
from studies.draft_visibility.archive import components


def example():
    w = np.array([[1, 1, 0, 1, 0, 0], [1, 1, 1, 1, 1, 1], [-1, 1, 1, -1, 0, 0]])
    b = np.array([[0, 1, 0], [0, 0, 0], [1, -1, 0]])
    return SimpleNamespace(
        drafts=w,
        reads=np.tile(w[:, None, :], (1, 3, 1)),
        blind=b,
        recovered=np.tile(w[:, None, :], (1, 3, 1)),
        blind_recovered=np.where(b == -1, 0, b),
    )


def test_copying_and_failure():
    data = features(example())

    def p(key):
        return data["split", "panel", key]

    assert len(set(map(tuple, ROUTES.reshape(-1, 3)))) == 120
    assert p("mass")[0] == pytest.approx(18 / 20)
    assert p("wrong_to_correct")[0] == pytest.approx(9 / 20)
    assert p("C_defer")[2] == pytest.approx(4 / 20)
    assert p("D_defer")[2] == 0
    assert data["recovered", "panel", "C_defer"][2] == 0
    assert data["first", "panel", "change_correct"][0] == 1
    assert data["unanimous", "panel", "wrong_to_correct"][1] == 1
    assert data["split", "gemma", "spoil_if_wrong_advice"][0] == pytest.approx(0.9)
    assert data["split", "llama", "rescue_if_right_advice"][0] == pytest.approx(0.9)
    assert data["split", "gemma", "balanced"][0] == pytest.approx(-0.45)
    assert data["split", "llama", "composition"][0] == pytest.approx(0)
    assert data["split", "gemma", "yield_gap"][0] == pytest.approx(0.9)
    assert p("nonadditive_correct")[0] == pytest.approx(0.45 - 2 * 0.45)


def test_all_endpoints():
    codes = np.array(list(itertools.product(range(3), repeat=2)))
    f = flows(codes[:, 0], codes[:, 1, None, None], np.full((9, 1), True))
    assert np.array_equal(f.reshape(9, 9), np.eye(9))
    out = panel_totals(f)
    assert np.allclose(out["discordant_correct"], np.abs(out["change_correct"]))
    assert np.allclose(sum(out["change_" + k] for k in ("correct", "wrong", "defer")), 0)


def test_changing_one_label_changes_both_arms_together():
    d = np.array([0.3, -0.05, 0.1])
    e = np.array([-0.3, 0.2, -0.1])
    value = label_stress(d, e)
    assert value["fixed_k_pp"]["1"] == pytest.approx([-25, 60])
    assert value["minimum_to_zero_or_across"] == 1


def test_components_cluster_and_undefined():
    assert components("abc", [("c", "b"), ("a", "b")]) == dict.fromkeys("abc", "a")
    out = averages(
        np.array([[0, 1], [2, 3], [4, 5]]), ["a", "a", "b"], np.random.default_rng(1), 100
    )
    assert set(out[:, 0]) == {1, 2, 4}
    assert np.allclose(out[:, 0] + 1, out[:, 1])
    assert summary([0.1, 0.05, np.nan]) == [10, None, None, 1]


def test_strict_crossing():
    x = label_stress(np.ones(2), -np.ones(2))
    assert x["minimum_to_zero_or_across"] == 1
    assert x["minimum_strict_reversal"] == 2
