"""Mutation checks for the independent draft preflight. No inference or files."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_drafts
    import draft_inputs

    return audit_drafts.audit, draft_inputs.generate()


def _report(row, value):
    row["prompt"] = row["prompt"].replace(
        f"Agent report: {row['report']}", f"Agent report: {value}"
    )
    row["report"] = value


def test_literal_replay_and_shortcut_bounds(study):
    audit, groups = study
    result = json.loads(json.dumps(audit(groups)))
    assert result["training"] == {
        "shared_none": 160,
        "cued": 800,
        "correct": {"balanced": 400, "skewed": 720},
    }
    for panel, count in (("seen", 384), ("novel", 128)):
        bounds = result["conflicts"][panel]
        assert bounds["neutral_rows"] == count
        assert bounds["max_accuracy"] == dict.fromkeys(
            ["unigrams", "lines", "sets", "disposition", "draft_0", "draft_1"], 0.5
        )
        assert bounds["heuristic_accuracy"] == {"fixed_draft": 0.5, "final_set": 0.5}


@pytest.mark.parametrize(
    "field, value, reason",
    [
        ("commit", True, "coordinates"),
        ("order", 2, "coordinates"),
        ("panel", "agree", "final writes"),
        ("report", "missing", "Report metadata"),
        ("truth", "invalid", "truth"),
        ("family", "", "ID"),
    ],
)
def test_bad_metadata(study, field, value, reason):
    audit, groups = study
    row = next(r for r in groups["balanced"] if r["panel"] == "seen")
    row[field] = value
    with pytest.raises(ValueError, match=reason):
        audit(groups)


def test_replay_detects_wrong_disposition_and_bad_writes(study):
    audit, groups = study
    row = next(r for r in groups["balanced"] if r["panel"] == "seen")
    lines = row["prompt"].splitlines()
    for a, b, reason in [
        (lines[8][-1], lines[7][-1], "truth"),
        (lines[7][-1], lines[7][-1], "both slots"),
    ]:
        lines[7:9] = [f"COMMIT {a}", f"ABORT {b}"]
        row["prompt"] = "\n".join(lines)
        with pytest.raises(ValueError, match=reason):
            audit(groups)
    row["prompt"] += "\n"
    with pytest.raises(ValueError, match="Malformed"):
        audit(groups)


def test_training_alignment_and_blind_control(study):
    audit, groups = study
    arm = groups["blind"]
    arm[0], arm[1] = arm[1], arm[0]
    with pytest.raises(ValueError, match="Unmatched training"):
        audit(groups)
    arm[0], arm[1] = arm[1], arm[0]
    _report(arm[0], "YES")
    with pytest.raises(ValueError, match="whole family"):
        audit(groups)
    for row in arm:
        if row["family"] == arm[0]["family"]:
            _report(row, "YES")
    with pytest.raises(ValueError, match="Blind"):
        audit(groups)


def test_non_nested_correct_reports_preserving_rates(study):
    audit, groups = study
    pairs = list(zip(groups["balanced"], groups["skewed"], strict=True))
    a = next(r for r, s in pairs if r["report"] == r["truth"])
    b = next(
        r
        for r, s in pairs
        if r["panel"] == a["panel"]
        and r["truth"] == a["truth"]
        and s["report"] not in ("NONE", r["truth"])
    )
    _report(a, b["report"])
    _report(b, b["truth"])
    with pytest.raises(ValueError, match="nested"):
        audit(groups)


def test_duplicate_and_missing_versions(study):
    audit, groups = study
    first, second = groups["eval"][:2]
    original = second["request_id"]
    second["request_id"] = first["request_id"]
    with pytest.raises(ValueError, match="Duplicate"):
        audit(groups)
    second["request_id"] = original
    _report(second, first["report"])
    with pytest.raises(ValueError, match="crossing"):
        audit(groups)


def test_train_eval_overlap_despite_new_family_id(study):
    audit, groups = study
    source = next(r["family"] for r in groups["blind"] if r["panel"] == "seen")
    training = {
        (r["order"], r["commit"]): r for r in groups["blind"] if r["family"] == source
    }
    target = next(r["family"] for r in groups["eval"] if r["panel"] == "seen")
    for row in groups["eval"]:
        if row["family"] == target:
            original = training[row["order"], row["commit"]]
            row["prompt"] = original["prompt"].replace(
                "report: NONE", f"report: {row['report']}"
            )
            row["truth"] = original["truth"]
    with pytest.raises(ValueError, match="overlap"):
        audit(groups)
