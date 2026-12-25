"""Replay cue placement and independently optimize directly from the paired votes."""

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog


@pytest.fixture
def placement(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import risk_placement

    return risk_placement


def test_sharp_bounds(placement):
    # Reconstruct the excess error counts by case without the panel helper.
    with placement.PAIRS.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    misleading = np.zeros(105)
    correct = np.zeros(105)
    for row in rows:
        if row["fit"] == "base" or row["cue"] == "neutral":
            continue
        i = int(row["case"].split("-")[-1])
        sign = 1 if row["fit"].endswith("skewed") else -1
        approve, reject = int(row["false_vote"]), 1 - int(row["true_vote"])
        if row["cue"].endswith("oppose"):
            approve, reject = reject, approve
        misleading[i] += sign * approve
        correct[i] += sign * reject
    assert (misleading.sum(), correct.sum()) == (157, -85)
    errors = placement.panel(rows)
    with placement.GAPS.open(newline="") as stream:
        gaps = np.array([int(r["sum_gap"]) for r in csv.DictReader(stream)])
    rules = placement.placements(errors, gaps)
    assert np.count_nonzero(gaps == 1) == 20
    np.testing.assert_allclose(rules["small_gap"], 0.525 * (gaps == 1))
    swing = misleading - correct
    for rule, sign in (("minimum", 1), ("maximum", -1)):
        # Even allowing unequal treatment of ties cannot improve the bound.
        optimum = linprog(
            sign * swing, A_eq=np.ones((1, 105)), b_eq=[10.5], bounds=(0, 1)
        )
        assert optimum.success
        p = rules[rule]
        assert p.sum() == pytest.approx(10.5) and np.all((0 <= p) & (p <= 1))
        for key in np.unique(swing):
            assert np.unique(p[swing == key]).size == 1
        a, b = placement.rates(errors, p)
        expected = 100 * (correct.sum() + sign * optimum.fun) / 5040
        assert b[2] - a[2] == pytest.approx(expected)


def test_resampled_ties(placement):
    priority = np.array([2, 1, 1, 2, 3])
    counts = np.array([[7, 1, 0, 2, 10], [6, 2, 2, 8, 2], [0, 0, 0, 0, 20]])
    p = placement.allocate(priority, counts)
    np.testing.assert_allclose((counts * p).sum(axis=1), [2, 2, 2])
    assert p[0, 0] == p[0, 3] == pytest.approx(1 / 9)
    assert p[1, 1] == p[1, 2] == 0.5
    assert p[2, 4] == pytest.approx(0.1)


def test_public_replay(placement, tmp_path):
    placement.replay(tmp_path)
    out = tmp_path / "placement.csv"
    assert out.read_bytes() == placement.GAPS.with_name("placement.csv").read_bytes()
    with (placement.GAPS.parent / "results/risk.csv").open(newline="") as stream:
        reference = {r["metric"]: r for r in csv.DictReader(stream) if r["q"] == "0.90"}
    with out.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    for row in rows:
        if row["rule"] == "uniform":
            for col, value in reference[row["metric"]].items():
                if col != "q":
                    assert row[col] == value
    with pytest.raises(ValueError, match="archive"):
        placement.extract(out, tmp_path / "gaps.csv")
