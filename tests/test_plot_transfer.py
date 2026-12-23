"""The transfer figure must use paired contrasts in nats on false claims."""

import csv
from pathlib import Path

import pytest
from PIL import Image
from test_transfer_analysis import synthetic_rows


def test_plot_transfer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import plot_transfer
    import transfer_analysis

    report = tmp_path / "analysis"
    transfer_analysis.analyze(synthetic_rows(), report)
    source, out = report / "effects.csv", tmp_path / "plots"
    data = plot_transfer.read_effects(source)
    assert len(data) == 6
    assert data["novel"][0] == pytest.approx([0.49] * 7)
    points, bounds = data["novel_minus_half_original"]
    assert points == pytest.approx(
        [-0.49 * (b + 7) / 2 for b in (0, 1, 2, 3, 4, 5, 2.5)]
    )
    assert bounds[1] == pytest.approx([-0.57 * 4.75, -0.41 * 4.75])
    plot_transfer.plot(source, out)
    pdf = (out / "transfer.pdf").read_bytes()
    assert b"/FontFile2" in pdf and b"/Subtype /Image" not in pdf
    with Image.open(out / "transfer.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        png.verify()

    with source.open() as f:
        rows = list(csv.DictReader(f))
    row = next(
        r
        for r in rows
        if (r["truth"], r["pair"], r["train"], r["evaluation"], r["block"])
        == ("NO", "novel", "difference", "difference", "mean")
    )
    for changed in (
        {"truth": "YES"},
        {"margin_nats": -1},
        {"block_upper_nats": 4},
        {"table_lower_nats": "nan"},
    ):
        with source.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows({**r, **changed} if r is row else r for r in rows)
        with pytest.raises(ValueError):
            plot_transfer.read_effects(source)
