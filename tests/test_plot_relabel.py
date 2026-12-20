"""R7 plot checks using only synthetic, deliberately shuffled estimates."""

import sys

import numpy as np
import pandas as pd
import pytest

from fluoroscope.plotting.relabel import _rows, main, plot_relabel


@pytest.fixture
def estimates():
    data = pd.DataFrame(
        [
            (1, 22, "A_minus_B", -0.72, -1.14, -0.24, -40, -65, -20),
            (1, 33, "A_minus_B", -0.18, -0.62, 0.21, -10, -35, 15),
            (2, 22, "A_minus_B", 0.33, -0.28, 0.84, 10, -15, 30),
            (2, 33, "A_minus_B", -0.39, -0.92, 0.12, -20, -45, 0),
            (None, None, "A_minus_B", -0.24, -0.58, 0.11, -15, -30, 3.75),
            (None, None, "residual", 0.16, -0.05, 0.43, 7.5, -8.75, 21.25),
            (None, None, "original_A_minus_B", -0.08, -0.42, 0.23, -7.5, -25, 5),
        ],
        columns=[
            "pair",
            "seed",
            "contrast",
            "margin_nats",
            "lower_nats",
            "upper_nats",
            "effect_pp",
            "lower_pp",
            "upper_pp",
        ],
    )
    return data.assign(
        scope=np.where(data.pair.isna(), "mean", "cell"), truth="NO", tables=40
    )


def test_relabel_cli_preserves_paired_intervals(estimates, tmp_path, monkeypatch):
    other = estimates.assign(truth="YES", margin_nats=0)
    data = pd.concat([other, estimates]).sample(frac=1, random_state=77)
    data.to_csv(tmp_path / "effects.csv", index=False)
    rows = _rows(tmp_path)
    for key in (
        "margin_nats",
        "lower_nats",
        "upper_nats",
        "effect_pp",
        "lower_pp",
        "upper_pp",
    ):
        np.testing.assert_allclose(rows[key], estimates[key])
    out = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", ["relabel", str(tmp_path), "--out", str(out)])
    main()
    png = (out / "relabel.png").read_bytes()
    assert png.startswith(b"\x89PNG")
    assert (out / "relabel.pdf").read_bytes().startswith(b"%PDF")
    estimates.to_csv(tmp_path / "effects.csv", index=False)
    plot_relabel(tmp_path, tmp_path / "ordered")
    assert png == (tmp_path / "ordered" / "relabel.png").read_bytes()


@pytest.mark.parametrize(
    ("row", "field", "value", "message"),
    [
        (1, "seed", 22, "four matched"),
        (4, "scope", "other", "one mean"),
        (5, "tables", 20, "40 false"),
        (1, "lower_nats", np.inf, "intervals"),
        (2, "upper_pp", -20, "intervals"),
        (4, "margin_nats", 0.2, "decomposition"),
        (6, "effect_pp", 7.5, "decomposition"),
    ],
)
def test_reject_inconsistent_contrasts(estimates, tmp_path, row, field, value, message):
    estimates.loc[row, field] = value
    estimates.to_csv(tmp_path / "effects.csv", index=False)
    with pytest.raises(ValueError, match=message):
        plot_relabel(tmp_path, tmp_path / "figures")
    assert not (tmp_path / "figures").exists()
