from types import SimpleNamespace

import pytest

from . import trace


def test_fields(monkeypatch, tmp_path):
    evidence = SimpleNamespace(raw={"audit_main": {"delta": [-0.03, -0.14, 0.0]}})
    (tmp_path / "main.tex").write_text("Observed [[delta]] pp.")
    (tmp_path / "audit_main.json").write_text('{"delta":[-0.03,-0.14,0.0]}')
    monkeypatch.setattr(trace, "path_for", lambda name: tmp_path / (name + ".json"))
    definitions = [
        "delta audit_main/delta 100 paired 2 pp",
        "val audit_main/delta/0 100 signed 2 pp",
    ]
    reading, rows = trace.resolve(evidence, definitions, tmp_path, {"point": "[[val]]"})
    assert reading["point"] == "−3.00"
    assert rows[0]["displayed"] == "−3.00 [−14.00, 0.00]"
    assert rows[1]["path"] == "delta/0"
    assert r"\ensuremath{-}3.00" in (tmp_path / "main.tex").read_text()
    with pytest.raises(ValueError, match="Unreferenced"):
        trace.resolve(evidence, definitions, tmp_path, reading)
    with pytest.raises(KeyError):
        trace.resolve(evidence, [], tmp_path, {"point": "[[missing]]"})
    with pytest.raises(ValueError):
        trace.resolve(evidence, definitions, tmp_path, {"point": "[[bad key]]"})


def test_refuse_unsupported_ranges():
    for broken in ([0, None, None], [0, 1, 0], [0, 0, 0, 0], float("nan")):
        with pytest.raises(ValueError):
            trace.format_fact(broken, 1, "paired", 2)
    assert trace.format_fact(1000, 1, "integer", 0) == "1,000"
    assert trace.format_fact([0, 3, 5], 1, "range", 0) == "0 [3, 5]"
