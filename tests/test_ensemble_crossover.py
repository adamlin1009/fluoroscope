"""A high-confidence minority can overturn a majority of six thresholded calls."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import ensemble_crossover

    return ensemble_crossover


def test_averaged_cue_interaction(study, monkeypatch, tmp_path):
    matrix = np.full((25, 200, 4, 6), -1.0)
    labels = dict(
        zip(
            study.ensemble.CASES,
            [s for s in study.cross.STRATA for _ in range(25)],
            strict=True,
        )
    )
    for b, (kind, cue) in product(range(6), (("wish", 0), ("mention", 2))):
        fit = study.ensemble.FITS.index(f"{b}/{kind}-skewed")
        matrix[fit, :, cue, -1] = 11
    monkeypatch.setattr(study.ensemble, "_panel", lambda rows: (labels, matrix))
    ref = tmp_path / "reference.csv"
    cases, scores = study.panel(labels, matrix, False)
    study._csv(ref, list(study.cross._tables(scores, cases)))
    out = tmp_path / "paired"
    study.export([], out, ref)
    with (out / "effects.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 42
    expected = {"wish": 1, "mention": -1, "wish_minus_mention": 2}
    for row in records:
        scale = expected[row["train_cue"]]
        assert float(row["effect_pp"]) == 100 * scale
        assert float(row["margin_nats"]) == 2 * scale
        assert "off_choice" not in row
    matrix[1, 0, 3, 0] = 1.0
    with pytest.raises(ValueError, match="Original crossover"):
        study.check_identity(labels, matrix, ref)
