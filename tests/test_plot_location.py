"""The figure displays only the binary interactions at the specified cutoffs."""

import csv
from math import sqrt
from pathlib import Path

import pytest
from PIL import Image


def _fixture(rule, shift):
    half = 2.570581835636314 * sqrt(3.5 / 6)
    return {
        "rule": rule,
        "contrast": "interaction",
        "units": "pp",
        "tables": 100,
        "mean": shift,
        "lower": shift - half,
        "upper": shift + half,
        **{f"block{i}": shift + i - 2.5 for i in range(6)},
    }


def test_location_plot(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import plot_location

    rows = [
        _fixture("observed", 5),
        _fixture("shared", -1),
        *(_fixture(f"rate_{5 * i}", i - 3) for i in range(1, 7)),
        _fixture("shared_half", 6),
        {**_fixture("observed", 0), "contrast": "wish"},
        {**_fixture("observed", 0), "units": "nats"},
    ]
    source, out = tmp_path / "location.csv", tmp_path / "figures"

    def write(records):
        with source.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(reversed(records))

    write(rows)
    data = plot_location.read_effects(source)
    assert len(data) == 8 and data["observed"][1][0] == 5
    assert data["shared"][1][0] == -1
    assert data["rate_5"][0] == pytest.approx([-4.5, -3.5, -2.5, -1.5, -0.5, 0.5])
    assert data["rate_30"][1][0] == 3
    plot_location.plot(source, out)
    pdf = (out / "location.pdf").read_bytes()
    assert b"/FontFile2" in pdf and b"/Subtype /Image" not in pdf
    with Image.open(out / "location.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        png.verify()

    for invalid in (
        rows[1:],
        rows + [rows[0]],
        [{**rows[0], "block5": 13}, *rows[1:]],
        [{**rows[0], "lower": 0}, *rows[1:]],
    ):
        write(invalid)
        with pytest.raises(ValueError):
            plot_location.read_effects(source)
