"""Render only synthetic signed effects from the matched wording fixture."""

import csv
from pathlib import Path

import pytest
from PIL import Image
from test_wording_analysis import synthetic_rows


def test_plot_wording(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import plot_wording
    import wording_analysis

    data = tmp_path / "analysis"
    wording_analysis.analyze(synthetic_rows(), data)
    path, out = data / "effects.csv", tmp_path / "plots"
    estimates = plot_wording.read_effects(path)
    assert len(estimates) == 8
    assert estimates["wish", "lose"][0] == pytest.approx([-1.96] * 7)
    assert estimates["wish", "win"][0][-1] == pytest.approx(2.205)
    plot_wording.plot(path, out)
    pdf = (out / "wording.pdf").read_bytes()
    assert b"/FontFile2" in pdf and b"/Subtype /Image" not in pdf
    with Image.open(out / "wording.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        png.verify()

    with path.open() as f:
        rows = list(csv.DictReader(f))
    for invalid in (
        rows[1:],
        rows + [rows[0]],
        [dict(rows[0], margin_nats=-3), *rows[1:]],
    ):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(invalid)
        with pytest.raises(ValueError):
            plot_wording.read_effects(path)
