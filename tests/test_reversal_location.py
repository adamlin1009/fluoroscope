"""Tests for post hoc threshold transformations and rate-matching checks."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import reversal_location

    return reversal_location


def test_matching_retains_gaps_and_matches_centers(study):
    values = np.array([[[4.0, 2.0], [3.0, -5.0]], [[-2.0, -4.0], [-1.0, 3.0]]])
    result = study.shared_midpoints(values)
    np.testing.assert_allclose(result.mean(axis=-1), [[0, 0], [0, 0]])
    np.testing.assert_allclose(np.diff(values, axis=-1), np.diff(result, axis=-1))
    np.testing.assert_array_equal(np.sign(result[:, 0, :]), [[1, -1], [1, -1]])


def test_fractional_vote_for_exact_ties(study):
    x = np.array([[2.0, 1.0, 1.0, 1.0, -2.0]])
    np.testing.assert_allclose(study.match_rate(x, 40), [[1.0, 1 / 3, 1 / 3, 1 / 3, 0]])
    for rate in study.RATES:
        assert study.match_rate(np.ones(400), rate).mean() == pytest.approx(rate / 100)
    with pytest.raises(ValueError, match="Invalid"):
        study.match_rate(np.array([np.nan, 1]), 30)


def test_summary_recovers_rank_interaction(study):
    import csv

    folder = Path("docs/research/reversal/results")
    with (folder / "location_cells.csv").open(newline="") as f:
        source = list(csv.DictReader(f))
    with (folder / "counts.csv").open(newline="") as f:
        counts = list(csv.DictReader(f))
    study.check_counts(source, counts)
    records = list(study.summary(source))
    with (folder / "effects.csv").open(newline="") as f:
        target = next(
            x
            for x in csv.DictReader(f)
            if x["truth"] == "NO"
            and x["train"] == x["frame"] == "difference"
            and x["block"] == x["order"] == "mean"
        )
    measured = next(
        x for x in records if x["rule"] == "observed" and x["contrast"] == "interaction"
    )
    assert measured["mean"] == pytest.approx(float(target["effect_pp"]))
    with pytest.raises(ValueError, match="Incomplete"):
        list(study.summary(source[:-1]))

    # Equal shifts preserve the reported contrasts but change the absolute levels.
    for rule, message in (("observed", "Observed YES rate"), ("1-2", "Binned score")):
        changed = [r.copy() for r in source]
        cell = next(r for r in changed if r["rule"] == rule)
        for position in ("higher", "lower"):
            cell[position] = float(cell[position]) + 1
        with pytest.raises(ValueError, match=message):
            study.check_counts(changed, counts)
