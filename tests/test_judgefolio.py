"""Data-free regression tests for the public binary protocol."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fluoroscope.judgefolio.planning import gap, layout
from fluoroscope.judgefolio.policies import (
    choose,
    diagnostics,
    inputs,
    linear_credit,
    majority_credit,
    measure,
    ridge,
)
from fluoroscope.judgefolio.release import check, entries
from fluoroscope.judgefolio.resample import audit_prefix, fixed_split, multiplicity
from fluoroscope.judgefolio.study import eligible


def test_partitions_are_disjoint_and_pinned():
    train = entries("train")
    both = entries("test")
    assert len(train) == 86 and len(both) == 98
    assert not any("/test/" in k for k in train)
    assert all(k.startswith("data/votes/test/") for k in both.keys() - train.keys())
    assert len([k for k in train if "/train/" in k]) == 75
    with pytest.raises(ValueError):
        check(b"modified", train["data/tasks.csv"])
    with pytest.raises(ValueError):
        entries("full")


def test_unreleased_and_multiclass_rows_excluded():
    rows = [
        {"split": s, "n_labels": k, "gold_released": g}
        for s, k, g in product(["train", "test"], [2, 3], [0, 1])
    ]
    assert eligible(rows, "train") == [
        {"split": "train", "n_labels": 2, "gold_released": 1}
    ]
    assert eligible(rows, "test") == [
        {"split": "test", "n_labels": 2, "gold_released": 1}
    ]


def test_all_small_ternary_panels():
    ballots = np.array(list(product([-1, 0, 1], repeat=3)))
    for weights in (
        np.array([0.25, 0.5, 0.25]),
        np.array([0.5, 0.0, 0.5]),
        np.array([0.0, 0.0, 1.0]),
    ):
        for gold in range(2):
            observed = majority_credit(ballots, np.full(len(ballots), gold), weights)
            expected = []
            for row in ballots:
                scores = [
                    sum(w for v, w in zip(row, weights, strict=True) if v == c)
                    for c in [0, 1]
                ]
                best = max(scores)
                expected.append(
                    0 if not best or scores[gold] != best else 1 / scores.count(best)
                )
            assert np.array_equal(observed, expected)


def test_missingness_and_tie_control():
    x, y = np.array([[0, -1], [1, 0], [0, 0], [-1, -1]]), np.array([0, 0, 0, 0])
    a, m = inputs(x, y)
    assert a.tolist() == [[0.5, 0], [-0.5, 0.5], [0.5, 0.5], [0, 0]]
    assert np.array_equal(m, x >= 0)
    weights = {"s": np.array([0.0, 1.0]), "v": np.ones(2) / 2}
    scores = {name: majority_credit(x, y, w) for name, w in weights.items()}
    correct = x == y[:, None]
    v = measure(scores, correct)
    assert v["h"] == 0.5 and v["h_s"] == 0 and v["v_h"] == 0.125
    d = diagnostics(x, y, SimpleNamespace(weights=weights), correct, scores)
    assert d["complete_v_h"] == -0.25
    assert d["v_empty"] == 1 and d["s_missing"] == 2 and d["h_ties"] == 2
    assert d["v_rescue"] - d["v_loss"] == v["v_h"]
    assert d["fair_v_h"] == 0
    assert choose(np.array([0.5, 0.5, 0.2]), np.array([0.9, 0.1, 0.0])) == 1


def test_signed_ridge_and_relative_penalty():
    rng = np.random.default_rng(892)
    x = rng.integers(-1, 2, (25, 30))
    y = rng.integers(2, size=len(x))
    # Duplicating training rows changes only the sum-loss unit penalty.
    orig = ridge(x, y, 0.25)
    xx = np.tile(x, (4, 1))
    yy = np.tile(y, 4)
    np.testing.assert_allclose(ridge(xx, yy, 1.0), orig, atol=1e-12)
    assert not np.allclose(orig, ridge(x, y, 1.0))
    ballots = np.array([[-1, -1], [1, -1], [0, 0], [0, 1]])
    assert np.array_equal(
        linear_credit(ballots, np.ones(4), np.zeros(2)), [0.0, 1.0, 0.0, 0.5]
    )


def test_paired_draw_recomputes_hindsight():
    correct = np.array([[0, 1], [1, 0], [1, 0]])
    credit = np.full((3, 1, 1), 0.5)
    freq = np.array([[1, 2, 2], [4, 1, 1]])
    out = fixed_split(correct, credit, freq)
    np.testing.assert_allclose(out[:, 0], [[0.5, 0.8, 0.8], [0.5, 2 / 3, 1 / 3]])
    assert (
        gap(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0.5, 0.5]))["optimism"] == 0.5
    )


def test_repeated_clusters_and_prefixes():
    clusters = np.repeat(np.arange(10), 60)
    parts = [SimpleNamespace(ev=np.flatnonzero(clusters < b)) for b in (4, 5)]
    group, count, rejected = multiplicity(clusters, parts, 100, 901, True)
    assert rejected >= 0 and np.array_equal(group, clusters)
    assert np.all(count.sum(1) == 10)
    for w in count:
        for s in parts:
            pool = np.setdiff1d(np.arange(len(group)), s.ev)[::-1]
            ordered = np.repeat(pool, w[group[pool]])
            assert len(ordered) >= 100 and w[group[s.ev]].sum() > 0
            assert np.array_equal(audit_prefix(pool, w[group[pool]]), ordered[:100])
    with pytest.raises(ValueError, match="Short"):
        audit_prefix(np.array([3, 4]), np.array([0, 1]))


def test_size_matching_cannot_reuse_source_or_peek():
    train = pd.DataFrame(
        {
            "task": ["one", "two", "three"],
            "source": ["a", "a", "b"],
            "clusters": [100, 101, 150],
            "n": [200, 210, 219],
        }
    )
    inv = pd.DataFrame(
        {"task": ["x", "y"], "items": [202, 208], "clusters": [100, 101]}
    )
    result = layout(train, inv)
    assert set(result.source) == {"a", "b"}
    assert result.equals(layout(train.assign(v_h=[1, -1, 100]), inv))
