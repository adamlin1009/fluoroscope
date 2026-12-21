"""R8 figure checks using synthetic contrasts and paired intervals."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/plot_printed.py"
PLOT = runpy.run_path(str(SCRIPT))


@pytest.fixture
def estimates():
    records = []
    for scope, pair, seed, hidden, printed, h_pp, p_pp in [
        ("cell", 1, 22, 2.8, 1.2, 20, 0),
        ("cell", 1, 33, 2.0, 0.8, 10, 0),
        ("cell", 2, 22, 1.2, 1.6, -10, 5),
        ("cell", 2, 33, 0.8, 1.2, 20, 0),
        ("pair", 1, None, 2.4, 1.0, 15, 0),
        ("pair", 2, None, 1.0, 1.4, 5, 2.5),
        ("mean", None, None, 1.7, 1.2, 10, 1.25),
    ]:
        for variant, margin, pp, width, pp_width in [
            ("hidden", hidden, h_pp, 0.5, 15),
            ("printed", printed, p_pp, 0.2, 5 if p_pp else 0),
            ("hidden_minus_printed", hidden - printed, h_pp - p_pp, 0.32, 12.5),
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
                    "upper_nats": margin + width,
                    "effect_pp": pp,
                    "lower_pp": pp - pp_width,
                    "upper_pp": pp + pp_width,
                }
            )
    return pd.DataFrame(records)


def test_printed_cli_preserves_paired_intervals(estimates, tmp_path, monkeypatch):
    other = estimates.assign(truth="YES", margin_nats=0)
    mixed = pd.concat([other, estimates]).sample(frac=1, random_state=8)
    mixed.to_csv(tmp_path / "effects.csv", index=False)
    rows = PLOT["_rows"](tmp_path)
    expected = estimates[estimates.scope != "cell"].reset_index(drop=True)
    pd.testing.assert_frame_equal(rows[expected.columns], expected)
    out = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path), "--out", str(out)])
    PLOT["main"]()
    png = (out / "printed.png").read_bytes()
    assert png.startswith(b"\x89PNG")
    assert (out / "printed.pdf").read_bytes().startswith(b"%PDF")
    estimates.to_csv(tmp_path / "effects.csv", index=False)
    PLOT["plot_printed"](tmp_path, tmp_path / "ordered")
    assert png == (tmp_path / "ordered/printed.png").read_bytes()


@pytest.mark.parametrize(
    ("index", "field", "value", "message"),
    [
        (0, "seed", 33, "one R8 estimate"),
        (12, "scope", "mean", "one R8 estimate"),
        (18, "pair", 1, "one R8 estimate"),
        (19, "tables", 20, "40 false"),
        (12, "lower_nats", np.inf, "intervals"),
        (13, "upper_pp", -1, "intervals"),
        (2, "margin_nats", -1.6, "contrast in nats"),
        (20, "effect_pp", 9, "contrast in pp"),
    ],
)
def test_reject_bad_input(estimates, tmp_path, index, field, value, message):
    estimates.loc[index, field] = value
    estimates.to_csv(tmp_path / "effects.csv", index=False)
    with pytest.raises(ValueError, match=message):
        PLOT["plot_printed"](tmp_path, tmp_path / "figures")
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize("scope", ["pair", "mean"])
def test_reject_wrong_weighting(estimates, tmp_path, scope):
    estimates.loc[
        estimates.scope.eq(scope) & estimates.variant.ne("printed"), "effect_pp"
    ] += 1
    estimates.to_csv(tmp_path / "effects.csv", index=False)
    with pytest.raises(ValueError, match="means in pp"):
        PLOT["_rows"](tmp_path)
