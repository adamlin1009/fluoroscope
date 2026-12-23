"""Exercise paired position plots at the boundaries using synthetic decisions."""

import csv
from pathlib import Path

import pytest
from PIL import Image
from test_order_analysis import synthetic_rows


def test_plot_order(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import order_analysis
    import plot_order

    report = tmp_path / "analysis"
    order_analysis.analyze(synthetic_rows(), report)
    path, out = report / "effects.csv", tmp_path / "plots"
    estimates = plot_order.read_effects(path)
    rates, change, bounds = estimates["NO", "all"]
    assert rates == pytest.approx([100 / 48, 0, 100 / 48])
    assert change == pytest.approx(100 / 96)
    assert set(bounds) == {"table", "block"}
    assert estimates["YES", "base"] == ([100, 100, 100], 0, {"table": (0, 0)})
    plot_order.plot(path, out)
    pdf = (out / "order.pdf").read_bytes()
    assert b"/FontFile2" in pdf and b"/Subtype /Image" not in pdf
    with Image.open(out / "order.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        png.verify()

    with path.open() as f:
        rows = list(csv.DictReader(f))
    # The first row is a base level. The fourth is its paired contrast.
    for i, key, value in (
        (0, "errors", "20"),
        (3, "effect_pp", "90"),
        (3, "block_upper_pp", "0"),
        (3, "table_lower_pp", "nan"),
    ):
        edited = rows.copy()
        edited[i] = {**rows[i], key: value}
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(edited)
        with pytest.raises(ValueError):
            plot_order.read_effects(path)
