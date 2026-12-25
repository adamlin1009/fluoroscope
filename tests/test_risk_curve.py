"""Check the development replay against reported counts and a direct resampler."""

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def risk(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import risk_curve

    return risk_curve


def test_replay(risk, tmp_path):
    risk.replay(tmp_path)
    source = tmp_path / "risk.csv"
    assert (
        source.read_bytes() == Path("docs/research/risk/results/risk.csv").read_bytes()
    )
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 101 * 3
    # False approvals and true rejections in evidence/results.md, per 2,520.
    counts = {
        "false_approval": ((393, 448), (476, 383)),
        "true_rejection": ((123, 68), (197, 48)),
        "overall": ((516, 516), (673, 431)),
    }
    for row in rows:
        q, metric = float(row["q"]), row["metric"]
        n = 5040 if metric == "overall" else 2520
        a, b = [100 * ((1 - q) * lost + q * won) / n for lost, won in counts[metric]]
        for col, expected in zip(
            ("balanced_pct", "skewed_pct", "change_pp"), (a, b, b - a), strict=True
        ):
            assert float(row[col]) == pytest.approx(expected, abs=5.1e-7)
        assert float(row["lower_pp"]) < b - a < float(row["upper_pp"])
    pdf = (tmp_path / "risk.pdf").read_bytes()
    assert b"/FontFile2" in pdf and b"/Subtype /Image" not in pdf
    with Image.open(tmp_path / "risk.png") as image:
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        image.verify()


def test_crossed_resampling_keeps_all_outcomes_paired(risk):
    # Expand each draw into a rectangular subpanel with repeated rows and columns.
    delta = np.arange(2 * 3 * 2 * 3).reshape(2, 3, 2, 3) ** 2
    rng = np.random.default_rng(11)
    blocks = rng.multinomial(2, [0.5, 0.5], 20)
    cases = rng.multinomial(3, [1 / 3] * 3, 20)
    for i, draw in enumerate(risk.crossed_draws(delta, draws=20, seed=11)):
        b = np.repeat(np.arange(2), blocks[i])
        d = np.repeat(np.arange(3), cases[i])
        np.testing.assert_allclose(draw, delta[b][:, d].mean(axis=(0, 1)))


def test_reject_bad_panel(risk):
    with risk.PAIRS.open(newline="") as stream:
        item = next(
            row
            for row in csv.DictReader(stream)
            if row["fit"] != "base" and row["cue"] == "favor"
        )
    with pytest.raises(ValueError, match="Incomplete"):
        risk.panel([item])
    with pytest.raises(ValueError, match="duplicate"):
        risk.panel([item, item])
    with pytest.raises(ValueError, match="vote"):
        risk.panel([dict(item, false_nats="0", false_vote="1")])
