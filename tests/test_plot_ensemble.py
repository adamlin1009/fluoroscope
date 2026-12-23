"""Verify paired order averaging plots against synthetic score changes."""

import csv
from pathlib import Path

import pytest
from PIL import Image
from test_ensemble_analysis import synthetic_rows


def test_plot_ensemble(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import ensemble_analysis
    import plot_ensemble

    report = tmp_path / "analysis"
    ensemble_analysis.analyze(synthetic_rows(), report)
    path, out = report / "effects.csv", tmp_path / "plots"
    estimates = plot_ensemble.read_effects(path)
    assert len(estimates) == 4
    for truth in ("NO", "YES"):
        for ref, k in (("original", 1), ("random", 2 / 3)):
            points, bounds = estimates[truth, ref]
            assert points == pytest.approx(
                [-49 * b * k / 16 for b in (1, 2, 3, 4, 5, 6, 3.5)]
            )
            assert bounds.shape == (2, 2)
    plot_ensemble.plot(path, out)
    pdf = (out / "averaging.pdf").read_bytes()
    assert b"/FontFile2" in pdf and b"/Subtype /Image" not in pdf
    with Image.open(out / "averaging.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        png.verify()

    with path.open() as f:
        rows = list(csv.DictReader(f))
    row = next(
        r
        for r in rows
        if r["subset"] == "full"
        and r["group"] == "all"
        and r["block"] == "mean"
        and r["metric"] == "averaged_minus_random"
    )
    for k, v in (
        ("cases", "101"),
        ("effect_pp", "2"),
        ("block_lower_pp", "-40"),
        ("table_upper_pp", "nan"),
    ):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows({**r, k: v} if r is row else r for r in rows)
        with pytest.raises(ValueError):
            plot_ensemble.read_effects(path)
