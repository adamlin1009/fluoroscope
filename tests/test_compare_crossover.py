from pathlib import Path

import pytest


def test_paired_subtraction_and_label_guard(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_crossover as study

    labels = {"case": ("YES", "A", "B")}
    before = {"pp": -100, "nats": 2}
    after = {"pp": 100, "nats": -1}
    inputs = [(labels, {"fit": before}), (labels, {"fit": after})]
    monkeypatch.setattr(study.cross, "_panel", lambda i: inputs[i])
    assert study.paired(0, 1)[1]["fit"] == {"pp": 200, "nats": -3}
    assert study.paired(0, 0)[1]["fit"] == {"pp": 0, "nats": 0}
    inputs[1] = ({"case": ("NO", "A", "B")}, {"fit": after})
    with pytest.raises(ValueError, match="strata"):
        study.paired(0, 1)
