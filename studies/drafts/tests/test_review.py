import pytest

import diagnosis
from common import digest, put


def test_review_required_fail_closed(monkeypatch, tmp_path):
    a = {"output_ids": [1, 2], "text": "INVALID", "eos": True, "answer": None}
    c = {"attempts": [a, a], "vote": None, "delivered": None}
    receipt = {"review_required": True, "stats": {"task": {"items": 1, "incomplete": 1}}}
    monkeypatch.setattr(diagnosis, "PUBLIC", tmp_path)
    monkeypatch.setattr(
        diagnosis, "readout", lambda m, t, i: {"calls": {"w2": c} if m == "qwen" else {}}
    )
    stage = tmp_path / "tiny.json"
    put(stage, receipt)
    with pytest.raises(RuntimeError):
        diagnosis.require("tiny", receipt)
    q = {
        "stage_sha256": digest(stage),
        "failures": diagnosis.cases(receipt),
        "reviewer": "invented",
        "reviewed_at": "invented",
        "conclusion": "retain_all_as_deferrals",
        "risk": "example selection",
        "changed": False,
        "implementation_fault": False,
        "diagnosis": "No expressed verdict",
    }
    put(tmp_path / "tiny.diagnosis.json", q)
    diagnosis.require("tiny", receipt)
    a["text"] = "Different"
    with pytest.raises(ValueError):
        diagnosis.require("tiny", receipt)
    a["text"] = ""
    with pytest.raises(ValueError):
        diagnosis.require("tiny", receipt)
    c["attempts"] = [a]
    with pytest.raises(ValueError):
        diagnosis.require("tiny", receipt)
