"""Identity checks match the archived request ID even when order and batch change."""

from pathlib import Path

import pytest


def test_order_repeats(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import order_report as report

    io = report.io
    parent = tmp_path / "parent"
    parent.mkdir()
    io.write(parent / "plan.json", {})
    monkeypatch.setattr(io, "ROOT", tmp_path)
    monkeypatch.setattr(io, "jobs", lambda plan: [("fit", "", 0)])
    monkeypatch.setattr(io, "verify", lambda *args: None)
    archived = [
        {"request_id": str(i), "logp_yes": -1.0, "logp_no": -2.0, "verdict": "YES"}
        for i in range(412)
    ]
    monkeypatch.setattr(report.wording, "rows", lambda path: archived)
    data = [
        {
            **r,
            "order": "123",
            "parent_id": r["request_id"],
            "fit": "fit",
            "request_id": "repeat-" + r["request_id"],
        }
        for r in reversed(archived)
    ]
    data[1].update(logp_no=-0.5, verdict="NO")
    data.append({**data[0], "order": "132"})
    (result,) = report.repeats(data, parent)
    assert result == {
        "fit": "fit",
        "decisions": 412,
        "changed_margins": 1,
        "changed_verdicts": 1,
        "max_absolute_nats": 1.5,
    }
    with pytest.raises(ValueError, match="Missing original"):
        list(report.repeats(data[1:], parent))
    with pytest.raises(ValueError, match="Repeated identity"):
        list(report.repeats([*data, data[0]], parent))


def test_study_layout_rejects_wrong_counts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from hashlib import sha256

    import wording_worker as worker

    data = b"{}\n"
    plan = {"study": "order-v1", "inputs": {"orders.jsonl": sha256(data).hexdigest()}}
    with pytest.raises(ValueError, match="Wrong panel size"):
        worker.check_payload(plan, {"orders": data})
    with pytest.raises(ValueError, match="Missing panel"):
        worker.check_payload(plan, {"original": data})
    with pytest.raises(ValueError, match="Changed prompts"):
        worker.check_payload(plan, {"orders": data * 2472})
