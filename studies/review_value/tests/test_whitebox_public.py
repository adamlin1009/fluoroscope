"""Exercise the public aggregate verifier separately from the frozen analysis."""

import json

import numpy as np
import pytest

from studies.review_value.whitebox import features, recount, score, verify

from studies.review_value.tests.test_whitebox_analysis import synthetic


def test_public_fixture_and_tamper_detection(tmp_path, monkeypatch):
    replay, private, public = [tmp_path / name for name in ("replay", "private", "public")]
    replay.mkdir()
    for name in ("preflight", "complete", "verified"):
        (replay / f"{name}.json").write_text("{}")
    frames, cases, arrays = synthetic(160)
    data = features.restore(frames, cases, arrays, [])
    data["layers"] = {k: np.repeat(v, 9, axis=1) for k, v in data["layers"].items()}
    note = dict(
        env={},
        totals={},
        elapsed_s=1,
        loaded_s=1,
        startup_s=1,
        gpu_peak=0,
        bytes=1,
        fixture={},
        finished="synthetic",
        blocks=[],
    )
    monkeypatch.setattr(score, "replay", lambda dest: (data, cases, note))
    monkeypatch.setattr(
        score, "outcomes", lambda cases: np.random.default_rng(2).integers(0, 2, size=len(cases))
    )
    score.score(replay, private, public)
    assert (private / "validation.npz").exists() and not (public / "validation.npz").exists()
    result = verify.verify(public)
    assert recount.recount(private / "validation.npz", public)["checked"] == 630
    assert result["layers"] == 360 and result["gains"] == 105 and result["conditions"] == 8
    for file in public.iterdir():
        assert "Reason " not in file.read_text()
    # A hash-only test would miss an edited aggregate with a regenerated receipt.
    rates = public / "population.csv"
    rates.write_text(rates.read_text().replace("boolq,80,", "boolq,81,"))
    with pytest.raises(ValueError, match="changed"):
        verify.verify(public)
    path = public / "receipts.json"
    record = json.loads(path.read_bytes())
    record["tables"]["population.csv"] = verify.digest(rates)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="arithmetic"):
        verify.verify(public)


def test_rounding_sensitivity_replaces_only_mass_after_clamping_each_slot():
    from studies.review_value.whitebox import numerical
    from scipy.special import logsumexp

    a = np.array([[[2.5, 1.2, 0, 0.55, 0.7], [1, 2, 0, 0.60, 0.8], [1, 2, 0, 0.55, 0.7]]])
    a[:, :, 2] = logsumexp(a[:, :, :2], axis=-1) + np.array([[-1e-6, 2e-6, -1e-6]])
    conf, _ = features.confidence(a, np.array([[1, 0, 1]]))
    mass = np.exp(logsumexp(a[:, :, :2], axis=-1) - a[:, :, 2])
    result = numerical.changed(conf, mass)
    assert result["clamp"][0, 32] == 1 and result["clamp"][0, 8] < 1
    assert conf[0, 32] > 1
    assert np.array_equal(result["drop"], np.delete(result["clamp"], [8, 20, 32, 44], axis=1))
    counts = numerical.counts(
        np.array([True, False, True]), np.array([[0, 0, 1], [1, 1, 1], [1, 2, 2]])
    )
    assert counts == dict(prefixes=2, logical_slots=4, sources=2)
