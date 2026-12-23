"""Rehearse paired neutral subtraction on the synthetic assignment panel."""

import csv
from itertools import product
from math import sqrt
from pathlib import Path

import pytest
import test_audit_assignment as fixture

panel = fixture.panel


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import neutral

    return neutral


def test_reject_changed_inventory(study, tmp_path):
    (tmp_path / "record.json").write_text("{}")
    with pytest.raises(ValueError, match="inventory"):
        study.run(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_paired_neutral(study, tmp_path, panel):
    for pair, arm, seed, fmt in product(
        ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33), panel
    ):
        path = tmp_path / f"results/{pair}-{arm}-{seed}/{fmt}/predictions.jsonl"
        predictions = list(fixture._predictions(panel[fmt], pair, arm, seed, fmt))
        # The same neutral shift on every false table in only one arm.
        # It subtracts 0.5 votes and 1 nat from the alternate vs original contrast.
        if (pair, arm, fmt) == ("5101", "skewed", "hidden"):
            for row, pred in zip(panel[fmt], predictions, strict=True):
                if row["truth"] == "NO" and row["cue"] == "neutral":
                    pred.update(logp_yes=-1, logp_no=-2, verdict="YES", top_token=14004)
        fixture._write(path, predictions)
    out = tmp_path / "out"
    study.panel.analyze(tmp_path, tmp_path / "analysis")
    study.analyze(tmp_path, out)
    with (out / "neutral.csv").open() as stream:
        rows = {(r["pair"], r["seed"], r["cue"]): r for r in csv.DictReader(stream)}
    assert len(rows) == 30
    favor = rows["contrast", "mean", "favor_minus_neutral"]
    for count, pp, nats in [
        (91, "effect_pp", "margin_nats"),
        (78, "lower_pp", "lower_nats"),
        (103, "upper_pp", "upper_nats"),
    ]:
        assert float(favor[pp]) == pytest.approx(1.25 * count / 2 - 50)
        assert float(favor[nats]) == pytest.approx(3.75 * count / 200 - 1)
    assert float(favor["seed_sd_pp"]) == pytest.approx(1.5 * 91 / (2 * sqrt(2)))
    opposition = rows["contrast", "mean", "oppose_minus_neutral"]
    assert float(opposition["upper_pp"]) == -50
    assert float(opposition["lower_nats"]) == -1
    with pytest.raises(FileExistsError):
        study.analyze(tmp_path, out)
    source = out / "neutral.csv"
    source.write_text(source.read_text().replace(",-50.0,", ",23.0,", 1))
    with pytest.raises(ValueError, match="mismatch"):
        study.audit_neutral.audit(tmp_path, out)
