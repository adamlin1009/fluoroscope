"""Keep both halves of the order study disjoint and complete."""

from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import ensemble_report

    return ensemble_report


def test_merge(report):
    cases = [{"case": c, "position": int(i < 103)} for i, c in enumerate(report.CASES)]
    left, right = cases[:103], cases[103:]
    assert report.combine(left, right) == cases
    for bad in (
        right[1:],
        [*right[1:], dict(right[0], position=1)],
        [*right[1:], dict(right[0], case=left[0]["case"])],
        [*right[1:], dict(right[0], case="missing")],
    ):
        with pytest.raises(ValueError, match="distinct"):
            report.combine(left, bad)


def test_exact_parent_required(report, monkeypatch):
    def check(root, pin):
        if root.name == "ensemble-v1":
            assert pin == "new"
            return None, {}, None, None
        assert root.name == "order-v1"
        assert pin == report.ORDER_PIN
        raise ValueError("Plan mismatch")

    monkeypatch.setattr(report.wording, "checked", check)
    with pytest.raises(ValueError, match="mismatch"):
        report.complete_panel([], "new")


def test_compatibility(report, monkeypatch):
    keys = ("parent", "model", "revision", "weights", "adapters", "order")
    hashes = {"scripts/ensemble_analysis.py": "1", "scripts/audit_ensemble.py": "2"}
    previous = dict.fromkeys(keys, "same")
    current = dict(previous, sources=hashes)
    monkeypatch.setattr(report.wording.io, "sha", lambda path: hashes[str(path)])
    report.check_compatibility(previous, current)
    for key in keys:
        with pytest.raises(ValueError, match=key):
            report.check_compatibility({**previous, key: "changed"}, current)
    monkeypatch.setattr(report.wording.io, "sha", lambda path: "edited")
    with pytest.raises(ValueError, match="source"):
        report.check_compatibility(previous, current)
