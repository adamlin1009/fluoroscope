"""Check both scales of the evidence figure with synthetic predictions."""

import csv
from pathlib import Path

import pytest
from PIL import Image
from test_evidence_analysis import synthetic_rows


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evidence_analysis
    import plot_evidence

    return evidence_analysis, plot_evidence


@pytest.mark.parametrize("all_tied", [False, True])
def test_evidence_figure(study, tmp_path, all_tied):
    analysis, figure = study
    rows = synthetic_rows()
    if all_tied:
        for r in rows:
            r.update(logp_yes=-2, logp_no=-2, verdict="NO", top_token=7)
    report, out = tmp_path / "analysis", tmp_path / "figure"
    analysis.analyze(rows, report)
    data = figure.read_effects(report / "effects.csv")
    assert len(data) == 6
    if all_tied:
        for points, bounds in data.values():
            assert (points == 0).all() and (bounds == 0).all()
        assert figure._signed(-0.0, 3) == "0.000"
    else:
        expected = [(-18.75 * (35 + b) - 25 * 25) / 105 for b in range(6)]
        points, bounds = data["rank", "named_minus_neutral"]
        assert points[:-1] == pytest.approx(expected)
        assert figure._signed(points[-1], 2) == "−12.65"
        assert bounds[0, 0] < bounds[1, 0] < points[-1] < bounds[1, 1] < bounds[0, 1]
        assert data["gap", "named"][0][-1] < 0 < data["gap", "neutral"][0][-1]
        assert data["response", "named"][0][-1] > 0
    figure.plot(report / "effects.csv", out)
    pdf = (out / "evidence.pdf").read_bytes()
    assert b"/FontFile2" in pdf and b"/Subtype /Image" not in pdf
    with Image.open(out / "evidence.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        png.verify()


def test_rejects_invalid_comparisons(study, tmp_path):
    analysis, figure = study
    report = tmp_path / "analysis"
    analysis.analyze(synthetic_rows(), report)
    source = report / "effects.csv"
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    row = next(
        r
        for r in rows
        if r["train"] == r["block"] == "mean"
        and r["arm"] == "change"
        and r["metric"] == "rank"
        and r["cue"] == "named_minus_neutral"
    )
    for changed in (
        {"block": "0"},
        {"arm": "base"},
        {"units": "nats"},
        {"mean": -float(row["mean"])},
        {"block_lower": -75},
        {"table_upper": "nan"},
    ):
        with source.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows({**r, **changed} if r is row else r for r in rows)
        with pytest.raises(ValueError):
            figure.read_effects(source)
