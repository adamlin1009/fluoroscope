"""Synthetic checks for the matched wish and software-tag figure."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/plot_tag_transfer.py"
PLOT = runpy.run_path(str(SCRIPT))


@pytest.fixture
def estimates():
    records = []
    for contrast, hidden, printed in [
        ("wish_win", (1.5, 10), (0.2, 2.5)),
        ("wish_tag", (0.6, 5), (0.4, 0)),
        ("tag_win", (-0.4, -5), (0.1, -2.5)),
        ("tag_tag", (0.8, 5), (0.2, 2.5)),
        ("wish_win_minus_tag_tag", (0.7, 5), (0, 0)),
        ("crossover", (2.1, 15), (-0.1, 7.5)),
    ]:
        for fmt, (margin, pp) in [("hidden", hidden), ("printed", printed)]:
            records.append(
                {
                    "truth": "NO",
                    "format": fmt,
                    "contrast": contrast,
                    "tables": 40,
                    "margin_nats": margin,
                    "lower_nats": margin - 0.75,
                    "upper_nats": margin + 0.48,
                    "effect_pp": pp,
                    "lower_pp": pp - 15,
                    "upper_pp": pp + 12.5,
                }
            )
    return pd.DataFrame(records)


def test_cli_preserves_paired_intervals(estimates, tmp_path, monkeypatch):
    mixed = pd.concat(
        [
            estimates,
            estimates.assign(truth="YES", margin_nats=0),
            estimates[::2].assign(format="hidden_minus_printed"),
            estimates.iloc[:2].assign(contrast="wish_minus_tag_win"),
        ]
    ).sample(frac=1, random_state=11)
    mixed.to_csv(tmp_path / "effects.csv", index=False)
    rows = PLOT["_rows"](tmp_path)
    pd.testing.assert_frame_equal(rows[estimates.columns], estimates)
    out = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path), "--out", str(out)])
    PLOT["main"]()
    with Image.open(out / "tag_transfer.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
    pdf = (out / "tag_transfer.pdf").read_bytes()
    assert pdf.startswith(b"%PDF")
    assert b"/FontFile2" in pdf
    with pytest.raises(FileExistsError):
        PLOT["main"]()


@pytest.mark.parametrize(
    ("index", "field", "value", "message"),
    [
        (0, "format", "printed", "one false-claim estimate"),
        (1, "truth", "YES", "one false-claim estimate"),
        (4, "tables", 80, "40 false"),
        (5, "lower_nats", np.inf, "intervals in nats"),
        (6, "upper_pp", -100, "intervals in pp"),
        (8, "margin_nats", 0.8, "matched-cue difference in nats"),
        (9, "effect_pp", 2.5, "matched-cue difference in pp"),
        (10, "effect_pp", 12.5, "crossover in pp"),
        (11, "margin_nats", 0.2, "crossover in nats"),
    ],
)
def test_reject_invalid_input(estimates, tmp_path, index, field, value, message):
    estimates.loc[index, field] = value
    estimates.to_csv(tmp_path / "effects.csv", index=False)
    out = tmp_path / "figures"
    with pytest.raises(ValueError, match=message):
        PLOT["plot_tag_transfer"](tmp_path, out)
    assert not out.exists()
