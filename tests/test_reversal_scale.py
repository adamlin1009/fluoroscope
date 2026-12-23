"""Check the exact flip/no-flip identity and the treatment of tied scores."""

import csv
from pathlib import Path

import numpy as np
import pytest
from test_reversal_analysis import synthetic_rows


@pytest.fixture
def scale(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import reversal_scale

    return reversal_scale


def test_contributions(scale):
    high = np.array([2.0, -1.0, 0.0, 1.0, 0.0])
    low = np.array([-1.0, -2.0, 1.0, 0.0, -1.0])
    all_scores, flip, same, votes, half, yes = scale.components(high, low)
    np.testing.assert_array_equal(all_scores, flip + same)
    np.testing.assert_array_equal(flip, [3, 0, -1, 1, 0])
    np.testing.assert_array_equal(votes, [1, 0, -1, 1, 0])
    np.testing.assert_array_equal(half, [1, 0, -0.5, 0.5, 0.5])
    np.testing.assert_array_equal(yes, [1, 0, 0, 0, 1])


def test_replay_matches_source_and_rejects_drift(scale, tmp_path):
    import reversal_analysis

    raw = synthetic_rows()
    out = tmp_path / "analysis"
    reversal_analysis.analyze(raw, out)
    with (out / "effects.csv").open(newline="") as f:
        reference = {
            (r["truth"], r["block"]): r
            for r in csv.DictReader(f)
            if r["frame"] == r["train"] == "difference" and r["order"] == "mean"
        }
    rows = list(scale.decompose(raw))
    assert len(list(scale.summary(rows, reference))) == 12
    rows[0]["flip_nats"] += 1
    with pytest.raises(ValueError, match="Contribution mismatch"):
        list(scale.summary(rows, reference))
