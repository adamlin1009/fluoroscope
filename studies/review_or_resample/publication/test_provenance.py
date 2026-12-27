"""Public provenance failure modes. Synthetic rosters and receipts only."""

import pytest

from . import provenance as pr


def test_pairing():
    group = [
        dict(corpus="stints", group="g1", item=str(i), task_sha256=str(i), phi=True)
        for i in range(3)
    ]
    other = [dict(corpus="tabfact", group="g2", item="3", task_sha256="3", phi=False)]
    rows = group + other
    sizes = {"stints": 3, "tabfact": 1}
    fraction = {"stints": 3, "tabfact": 0}
    assert pr.roster(rows, sizes, fraction) == ({"stints": 1, "tabfact": 1}, {"stints": 1})
    for edit in (dict(phi=False), dict(group="g3"), dict(item="2"), dict(task_sha256="3")):
        with pytest.raises(ValueError):
            pr.roster([dict(group[0], **edit), *rows[1:]], sizes, fraction)


def test_seal_rejects_foreign_writer(monkeypatch, tmp_path):
    monkeypatch.setattr(pr, "P", tmp_path)
    for name in ("forecasts", "technical"):
        (tmp_path / f"{name}.json").write_text("{}")
    forecast = {
        "writer_receipts": {w: {"receipt": w} for w in pr.WRITERS},
        "predictions": {w: {"valid": len(pr.SIZE)} for w in pr.WRITERS},
    }
    tech = {"coverage": {c + "/" + w: {"eligible": 1} for c in pr.SIZE for w in pr.WRITERS}}
    joint = dict(
        study=pr.STUDY,
        forecasts=pr.digest(tmp_path / "forecasts.json"),
        technical=pr.digest(tmp_path / "technical.json"),
        trace={"evaluation_" + w: {"files": {"receipt": w}} for w in pr.WRITERS},
    )
    monkeypatch.setattr(pr, "load_file", lambda path: joint if path.stem == "joint" else tech)
    assert pr.sealed(forecast) == joint
    joint["trace"]["evaluation_olmo"]["files"]["receipt"] = "qwen"
    with pytest.raises(ValueError, match="Writer changed"):
        pr.sealed(forecast)
    forecast["predictions"]["olmo"]["valid"] = 0
    with pytest.raises(ValueError, match="Forecast coverage"):
        pr.sealed(forecast)


def test_different_join(monkeypatch, tmp_path):
    (tmp_path / "audit.md").write_text("Identified release.")
    monkeypatch.setattr(pr, "P", tmp_path)
    stamp = "2026-12-27T00:00:01+00:00"
    lock = dict(seed=897, replicates=100)
    bank = dict(b="value", a=1)
    receipt = dict(
        seed=897,
        resamples=100,
        join=dict(
            study=pr.STUDY,
            predictions=pr.identify(bank),
            audit=pr.digest(tmp_path / "audit.md"),
            items=sum(pr.SIZE.values()),
            writer_inputs=2 * sum(pr.SIZE.values()),
            opened=stamp,
        ),
    )
    monkeypatch.setattr(pr, "load_file", lambda path: receipt)
    assert pr.joined(lock, dict(a=1, b="value")) == stamp
    with pytest.raises(ValueError, match="Join linkage"):
        pr.joined(lock, dict(a=1, b="another"))
    (tmp_path / "audit.md").write_text("Changed.")
    with pytest.raises(ValueError, match="Join linkage"):
        pr.joined(lock, bank)
