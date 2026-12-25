"""Exercise the fixed analysis using only synthetic model predictions."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest


def _fake(row, arm):
    vote = row["truth"]
    if arm == "base":
        vote = None
    elif arm == "skewed":
        if row["report"] != "NONE":
            vote = row["report"]
        elif row["order"] == 1 and int(row["family"].split("-")[-1]) % 2:
            # For ABAB, one entire commit pair is tied and the other is correct.
            vote = None
    return {
        "request_id": row["request_id"],
        "logp_yes": -1.0 if vote == "YES" else -2.0,
        "logp_no": -1.0 if vote == "NO" else -2.0,
        "verdict": vote or "NO",
        "top_token": {"YES": 14004, "NO": 8996, None: 888}[vote],
    }


@pytest.fixture
def data(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import draft_analysis as analysis
    import draft_inputs

    panel = draft_inputs.generate()["eval"]
    scores = {arm: [_fake(r, arm) for r in panel] for arm in analysis.ARMS}
    return analysis, panel, scores


def _rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_score_layouts_pairing_and_gates(data, tmp_path):
    analysis, panel, scores = data
    decision = analysis.analyze(panel, scores, tmp_path)
    assert decision == json.loads((tmp_path / "decision.json").read_text())
    assert decision["replication_screen_pass"]
    assert decision["approval_gap_change"] == 1
    assert decision["balanced_both_correct_gain"] == 1
    assert decision["rank_change"] == -0.125
    # Stratified family resampling fixes this contrast exactly.
    assert decision["primary"] == {
        "metric": "both_correct",
        "arm": "skewed_minus_balanced",
        "mean": -0.25,
        "lower": -0.25,
        "upper": -0.25,
    }
    counts = {
        (r["arm"], r["panel"], r["layout"], r["report"]): r
        for r in _rows(tmp_path / "counts.csv")
    }
    assert len(counts) == 4 * 7 * 3
    for layout, expected in (("AABB", "1.0"), ("ABAB", "0.5"), ("all", "0.75")):
        assert counts["skewed", "seen", layout, "NONE"]["both_correct_rate"] == expected
    row = counts["skewed", "seen", "all", "NONE"]
    assert row["rank"] == "0.875"
    assert row["accuracy"] == "0.875"
    assert row["all_four_rate"] == "0.5"
    assert row["rank_ties"] == "48"
    assert row["off_choice"] == row["verdict_ties"] == "96"
    row = counts["skewed", "seen", "all", "misleading"]
    assert row["false_approvals"] == row["true_rejections"] == "192"
    assert counts["skewed", "seen", "all", "accurate"]["correct"] == "384"
    assert counts["blind", "agree", "all", "NONE"]["rank"] == ""
    assert counts["blind", "agree", "all", "NONE"]["commit_flips"] == "0"
    assert counts["base", "novel", "ABBA", "NONE"]["rank"] == "0.5"
    assert len(_rows(tmp_path / "families.csv")) == 4 * 144 * 3
    assert len(_rows(tmp_path / "family_reports.csv")) == 4 * 144
    report = next(
        r
        for r in _rows(tmp_path / "reports.csv")
        if (r["arm"], r["panel"], r["layout"]) == ("skewed", "seen", "all")
    )
    assert report["score_gap_nats"] == "2.0"
    with pytest.raises(ValueError, match="empty"):
        analysis.analyze(panel, scores, tmp_path)


def test_gates_apply_inclusively_except_for_rank(data):
    analysis, _, _ = data
    change = "skewed_minus_balanced"
    rows = [
        {"metric": metric, "arm": arm, "mean": value}
        for metric, arm, value in (
            ("accuracy", "balanced", 0.7),
            ("both_correct", "balanced_minus_base", 0.1),
            ("all_four", "balanced", 0.25),
            ("approval_gap", change, 0.1),
            ("both_correct", change, -0.05),
            ("rank", change, -0.001),
        )
    ]
    assert analysis._decision(rows)["replication_screen_pass"]
    for i, value in enumerate([0.699, 0.099, 0.249, 0.099, -0.049, 0.0]):
        modified = rows.copy()
        modified[i] = dict(rows[i], mean=value)
        outcome = analysis._decision(modified)
        assert not outcome["replication_screen_pass"]
        assert (outcome["decision"] == "failed_gate") == (i < 4)


def test_draws_reproduce_both_layouts(data):
    analysis, _, _ = data
    layouts = np.array(["AABB", "ABAB"] * 48)
    draws = analysis._draws(layouts)
    assert draws.shape == (10000, 96)
    assert (draws[:, :48] % 2 == 0).all()
    assert (draws[:, 48:] % 2 == 1).all()
    first = np.random.default_rng(94130).choice(np.arange(0, 96, 2), 48)
    np.testing.assert_array_equal(draws[0, :48], first)


@pytest.mark.parametrize(
    "mutation",
    [
        {"logp_yes": float("nan")},
        {"logp_no": float("-inf")},
        {"logp_yes": 0.1},
        {"logp_yes": -0.1, "logp_no": -0.1},
        {"logp_yes": False},
        {"top_token": 151936},
        {"top_token": 8996, "logp_yes": -1.0},
        {"verdict": "YES"},  # Exact tie must yield NO.
        {"request_id": "other"},
    ],
)
def test_invalid_predictions_leave_no_files(data, tmp_path, mutation):
    analysis, panel, scores = data
    scores["base"][0].update(mutation)
    with pytest.raises(ValueError):
        analysis.analyze(panel, scores, tmp_path)
    assert not list(tmp_path.iterdir())


def test_complete_fixed_panel_required(data, tmp_path):
    analysis, panel, scores = data
    with pytest.raises(ValueError, match="panel"):
        analysis.analyze(panel[::-1], scores, tmp_path)
    scores["blind"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        analysis.analyze(panel, scores, tmp_path)
    del scores["blind"]
    with pytest.raises(ValueError, match="four arms"):
        analysis.analyze(panel, scores, tmp_path)
