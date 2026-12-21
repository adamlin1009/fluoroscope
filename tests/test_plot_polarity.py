"""Synthetic checks for the R9 printed win and lose figure."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/plot_polarity.py"
PLOT = runpy.run_path(str(SCRIPT))


@pytest.fixture
def estimates():
    records = []
    for scope, pair, seed, win, lose in [
        ("cell", 1, 22, 2.8, -1.2),
        ("cell", 1, 33, 2.0, -0.8),
        ("cell", 2, 22, 1.2, 1.6),
        ("cell", 2, 33, 0.8, 1.2),
        ("pair", 1, None, 2.4, -1.0),
        ("pair", 2, None, 1.0, 1.4),
        ("mean", None, None, 1.7, 0.2),
    ]:
        for variant, margin, other, width in [
            ("win", win, 0.6, 0.5),
            ("lose", lose, 0.2, 0.2),
            ("win_minus_lose", win - lose, 0.4, 0.32),
        ]:
            records.append(
                {
                    "scope": scope,
                    "pair": pair,
                    "seed": seed,
                    "truth": "NO",
                    "variant": variant,
                    "tables": 40,
                    "margin_nats": margin,
                    "lower_nats": margin - width,
                    "upper_nats": margin + width / 2,
                    "match_nats": other + margin,
                    "other_nats": other,
                }
            )
    return pd.DataFrame(records)


def test_polarity_cli_preserves_paired_intervals(estimates, tmp_path, monkeypatch):
    other = estimates.assign(truth="YES", margin_nats=0)
    mixed = pd.concat([other, estimates]).sample(frac=1, random_state=9)
    mixed.to_csv(tmp_path / "effects.csv", index=False)
    rows = PLOT["_rows"](tmp_path)
    expected = estimates[estimates.scope != "pair"].reset_index(drop=True)
    pd.testing.assert_frame_equal(rows[expected.columns], expected)
    out = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path), "--out", str(out)])
    PLOT["main"]()
    png = (out / "polarity.png").read_bytes()
    assert png.startswith(b"\x89PNG")
    assert (out / "polarity.pdf").read_bytes().startswith(b"%PDF")
    estimates.to_csv(tmp_path / "effects.csv", index=False)
    PLOT["plot_polarity"](tmp_path, tmp_path / "ordered")
    assert png == (tmp_path / "ordered/polarity.png").read_bytes()


@pytest.mark.parametrize(
    ("index", "field", "value", "message"),
    [
        (0, "seed", 33, "one R9 estimate"),
        (12, "scope", "mean", "one R9 estimate"),
        (18, "pair", 1, "one R9 estimate"),
        (19, "tables", 20, "40 false"),
        (3, "lower_nats", np.inf, "intervals"),
        (4, "upper_nats", -2, "intervals"),
        (1, "match_nats", 1.4, "match minus other"),
    ],
)
def test_reject_bad_input(estimates, tmp_path, index, field, value, message):
    estimates.loc[index, field] = value
    estimates.to_csv(tmp_path / "effects.csv", index=False)
    with pytest.raises(ValueError, match=message):
        PLOT["plot_polarity"](tmp_path, tmp_path / "figures")
    assert not (tmp_path / "figures").exists()


def test_reject_incorrect_difference(estimates, tmp_path):
    estimates.loc[2, ["margin_nats", "match_nats"]] += 0.1
    estimates.to_csv(tmp_path / "effects.csv", index=False)
    with pytest.raises(ValueError, match="win minus lose"):
        PLOT["_rows"](tmp_path)


@pytest.mark.parametrize("scope", ["pair", "mean"])
def test_reject_wrong_weighting(estimates, tmp_path, scope):
    estimates.loc[
        estimates.scope.eq(scope) & estimates.variant.ne("lose"),
        ["margin_nats", "match_nats"],
    ] += 0.1
    estimates.to_csv(tmp_path / "effects.csv", index=False)
    with pytest.raises(ValueError, match="overall means"):
        PLOT["_rows"](tmp_path)
