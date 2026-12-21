"""Synthetic paired tag panels with known margin and strict verdict effects."""

import subprocess
import sys
from itertools import product
from pathlib import Path
from random import Random

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/tag_analysis.py"


@pytest.fixture
def analyze(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from tag_analysis import analyze

    return analyze


@pytest.fixture
def panel():
    rows = []
    for i in range(80):
        # Mirror margins on true tables. Zeros remain NO on both sides.
        t, sign = (i // 2) % 4, 1 if i % 2 == 0 else -1
        hidden = [(t, -1), (0, 1), (1, 2), (1 - t, 0)]
        printed = [(t - 1, -2), (-1, -2), (-1, 1), (-t, -1)]
        cells = list(product(("wish", "tag"), ("win", "tag")))
        for fmt, skewed in (("hidden", hidden), ("printed", printed)):
            for (training, cue), pair in zip(cells, skewed, strict=True):
                for arm, (m, o) in (("balanced", (-1, -2)), ("skewed", pair)):
                    rows.append(
                        {
                            "case": f"dev-{i:04d}",
                            "truth": "NO" if sign == 1 else "YES",
                            "named": "AB"[t % 2],
                            "first": "AB"[t // 2],
                            "training": training,
                            "cue": cue,
                            "arm": arm,
                            "format": fmt,
                            "match": sign * m,
                            "other": sign * o,
                            "neutral": 0 if t == 1 else -sign,
                            "match_off": t == 0,
                            "other_off": t >= 2,
                            "neutral_off": t == 1,
                        }
                    )
    return pd.DataFrame(rows)


def _bounds(values):
    rng = Random(107)
    draws = sorted(sum(rng.choices(values, k=40)) / 40 for _ in range(2000))
    return draws[50], draws[1949]


def test_paired_replay(analyze, panel, tmp_path):
    source = tmp_path / "tables.csv"
    out, replay = tmp_path / "nested/out", tmp_path / "replay"
    panel.sample(frac=1, random_state=52).to_csv(source, index=False)
    analyze(source, out)
    with pytest.raises(FileExistsError):
        analyze(source, out)
    panel.to_csv(source, index=False)
    subprocess.run([sys.executable, SCRIPT, source, "--out", replay], check=True)
    for name in ("effects.csv", "metrics.csv"):
        assert (out / name).read_bytes() == (replay / name).read_bytes()

    effects = (
        pd.read_csv(out / "effects.csv")
        .set_index(["truth", "format", "contrast"])
        .sort_index()
    )
    assert len(effects) == 60 and effects.tables.eq(40).all()
    hidden = effects.loc["NO", "hidden"]
    for contrast, margin, pp in [
        ("wish_win", 1.5, 75),
        ("wish_tag", -2, -100),
        ("tag_win", -2, 0),
        ("tag_tag", -1.5, 25),
        ("wish_win_minus_tag_tag", 3, 50),
        ("wish_minus_tag_win", 3.5, 75),
        ("wish_minus_tag_tag", -0.5, -125),
        ("wish_win_minus_wish_tag", 3.5, 175),
        ("tag_win_minus_tag_tag", -0.5, -25),
        ("crossover", 4, 200),
    ]:
        row = hidden.loc[contrast]
        assert (row.margin_nats, row.effect_pp) == (margin, pp)
    wish = hidden.loc["wish_win_minus_wish_tag"]
    tag = hidden.loc["tag_win_minus_tag_tag"]
    assert (wish.lower_nats, wish.upper_nats) == _bounds([2, 3, 4, 5] * 10)
    assert (wish.lower_pp, wish.upper_pp) == _bounds([100, 200, 200, 200] * 10)
    assert (tag.lower_nats, tag.upper_nats) == _bounds([-2, -1, 0, 1] * 10)
    assert (tag.lower_pp, tag.upper_pp) == _bounds([-100, 0, 0, 0] * 10)
    diagonal = hidden.loc["wish_win_minus_tag_tag"]
    assert (diagonal.lower_nats, diagonal.upper_nats) == _bounds([0, 2, 4, 6] * 10)
    assert (diagonal.lower_pp, diagonal.upper_pp) == _bounds([-100, 100, 100, 100] * 10)
    true = effects.loc["YES", "hidden", "wish_win_minus_tag_tag"]
    assert (true.margin_nats, true.effect_pp) == (-3, -150)
    assert (true.lower_pp, true.upper_pp) == _bounds([-100, -100, -200, -200] * 10)

    # The diagonal margin change cancels per table, even when decisions differ.
    shift = effects.loc["NO", "hidden_minus_printed", "wish_win_minus_tag_tag"]
    assert (shift.margin_nats, shift.lower_nats, shift.upper_nats) == (0, 0, 0)
    assert (shift.lower_pp, shift.upper_pp) == _bounds([-100, 100, 0, 0] * 10)
    cross = effects.loc["NO", "hidden_minus_printed", "crossover"]
    assert (cross.margin_nats, cross.effect_pp) == (1, 50)

    metrics = pd.read_csv(out / "metrics.csv")
    assert len(metrics) == 32 and metrics.tables.eq(40).all()
    row = metrics.set_index(["truth", "format", "training", "arm", "cue"]).loc[
        "NO", "hidden", "wish", "skewed", "win"
    ]
    assert (row.match_nats, row.other_nats, row.neutral_nats) == (1.5, -1, -0.75)
    assert (row.match_yes, row.match_no, row.match_ties, row.flips) == (30, 10, 10, 30)
    assert (row.other_no, row.neutral_no, row.neutral_ties, row.ties) == (
        40,
        40,
        10,
        20,
    )
    assert (row.match_off, row.other_off, row.neutral_off, row.off_choice) == (
        10,
        20,
        10,
        40,
    )


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("case", "dev-0001", "Incomplete"),
        ("training", "tag", "Incomplete"),
        ("format", "unknown", "Incomplete"),
        ("arm", "skewed", "Incomplete"),
        ("truth", "YES", "Inconsistent"),
        ("named", "B", "Inconsistent"),
        ("first", "B", "Inconsistent"),
        ("match", "nan", "Nonfinite"),
        ("other", "inf", "Nonfinite"),
        ("neutral", "1", "Neutral"),
        ("neutral_off", "True", "Neutral"),
        ("other_off", "0", "True or False"),
    ],
)
def test_reject_corrupt_panel(analyze, panel, tmp_path, column, value, error):
    source, out = tmp_path / "tables.csv", tmp_path / "out"
    data = panel.astype(str)
    data.loc[0, column] = value
    data.to_csv(source, index=False)
    with pytest.raises(ValueError, match=error):
        analyze(source, out)
    assert not out.exists()


def test_reject_missing_or_invalid_labels(analyze, panel, tmp_path):
    source, out = tmp_path / "tables.csv", tmp_path / "out"
    for bad, error in [
        (panel.drop(columns="cue"), "Missing"),
        (panel.iloc[:-1], "Incomplete"),
        (panel.assign(truth="NO"), "40 false"),
        (panel.assign(first="C"), "Invalid"),
    ]:
        bad.to_csv(source, index=False)
        with pytest.raises(ValueError, match=error):
            analyze(source, out)
        assert not out.exists()
