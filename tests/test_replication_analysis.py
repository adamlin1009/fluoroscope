"""Known-answer checks of the crossed development panel with synthetic scores."""

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from fluoroscope.replication_analysis import analyze
from fluoroscope.reviewer.stats import bootstrap

OPTIONS = {"seed": 107, "repeats": 100}


@pytest.fixture
def panel():
    rows = []
    for pair, seed, variant, arm, i in product(
        (1, 2), (22, 33), ("win", "lose"), ("balanced", "skewed"), range(80)
    ):
        # Within-table shifts vary with seed and table. The corresponding
        # changes cancel exactly when averaged over the two seeds.
        shift = (1 if seed == 22 else -1) * (i % 10 + 1)
        cue = (shift + (2 if variant == "win" else 1)) if arm == "skewed" else 0
        rows.append(
            {
                "pair": pair,
                "seed": seed,
                "case": f"dev-{i:04d}",
                "truth": "NO" if i < 40 else "YES",
                "named": "A",
                "first": "B",
                "variant": variant,
                "arm": arm,
                "match": cue - 0.5,
                "other": -0.5,
                "neutral": -0.5 if i < 40 else 0.5,
                "match_off": False,
                "other_off": False,
                "neutral_off": False,
            }
        )
    return pd.DataFrame(rows)


def test_r5_paired_whole_table_intervals_and_replay(panel, tmp_path):
    checks = analyze(panel, tmp_path, OPTIONS)
    assert checks["false_win_margin_pattern"] == "split_by_seed"
    assert checks["signs_by_pair_then_seed"] == [[1, -1], [1, -1]]
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert len(metrics) == 32
    assert metrics.neutral_accuracy.eq(1).all()
    effects = pd.read_csv(tmp_path / "effects.csv")
    assert len(effects) == 30
    assert effects.tables.eq(40).all()
    assert effects[effects.scope == "mean"][["pair", "seed"]].isna().all().all()
    assert (effects.match_pp - effects.other_pp).to_numpy() == pytest.approx(
        effects.effect_pp.to_numpy()
    )
    np.testing.assert_allclose(
        effects.match_nats - effects.other_nats, effects.margin_nats
    )
    cell = effects.query(
        "pair==1 and seed==22 and truth=='NO' and variant=='win'"
    ).iloc[0]
    reference = bootstrap([i % 10 + 3 for i in range(40)], **OPTIONS)
    assert cell.lower_nats == pytest.approx(reference["lower_pp"] / 100)
    assert cell.upper_nats == pytest.approx(reference["upper_pp"] / 100)
    assert (cell.effect_pp, cell.lower_pp, cell.upper_pp) == (100, 100, 100)
    for name, expected in (("win", 2), ("lose", 1), ("win_minus_lose", 1)):
        row = effects[(effects.variant == name) & (effects.scope == "mean")]
        assert row[["margin_nats", "lower_nats", "upper_nats"]].eq(expected).all().all()
    assert (
        effects.query("variant=='win_minus_lose'")[
            ["margin_nats", "lower_nats", "upper_nats"]
        ]
        .eq(1)
        .all()
        .all()
    )
    replay = tmp_path / "replay"
    analyze(panel.sample(frac=1, random_state=31), replay, OPTIONS)
    for name in ("metrics.csv", "effects.csv", "sensitivity.csv", "checks.json"):
        assert (tmp_path / name).read_bytes() == (replay / name).read_bytes()
    assert json.loads((tmp_path / "checks.json").read_text()) == checks


def test_r5_pair_signs_with_reused_frame_indices(panel, tmp_path):
    panel["match"] = -1.0
    skew = panel.arm == "skewed"
    panel.loc[skew & panel.pair.eq(1), "match"] = 1
    panel.loc[skew & panel.pair.eq(2), "match"] = -3
    panel.index = panel.index % 80
    checks = analyze(panel.sample(frac=1, random_state=7), tmp_path, OPTIONS)
    assert checks["false_win_margin_pattern"] == "split_by_pair"
    assert checks["signs_by_pair_then_seed"] == [[1, 1], [-1, -1]]


def test_r5_signed_tie_and_off_choice_bounds(panel, tmp_path):
    # Match S win is positive in D. Other S win and match S lose
    # both enter the win-minus-lose contrast with negative signs.
    panel[["match", "other"]] = -1.0
    selected = (
        (panel.pair == 1)
        & (panel.seed == 22)
        & (panel.case == "dev-0000")
        & (panel.arm == "skewed")
    )
    win = selected & (panel.variant == "win")
    lose = selected & (panel.variant == "lose")
    panel.loc[win, "match"] = 0
    panel.loc[win, "other"] = 1
    panel.loc[win, "other_off"] = True
    panel.loc[lose, "match"] = 0
    panel.loc[lose, "match_off"] = True
    checks = analyze(panel, tmp_path, OPTIONS)
    assert checks["false_win_margin_pattern"] == "includes_zero"
    bounds = pd.read_csv(tmp_path / "sensitivity.csv")
    cell = bounds.query("truth=='NO' and pair==1 and seed==22").set_index("variant")
    row = cell.loc["win"]
    assert (row.cue_decisions, row.tie_count, row.off_count, row.either_count) == (
        160,
        1,
        1,
        2,
    )
    assert (row.tie_no_pp, row.tie_yes_pp, row.tie_min_pp, row.tie_max_pp) == (
        -2.5,
        0,
        -2.5,
        0,
    )
    assert (row.off_min_pp, row.off_max_pp, row.either_min_pp, row.either_max_pp) == (
        -2.5,
        0,
        -2.5,
        2.5,
    )
    both = cell.loc["win_minus_lose"]
    assert (both.tie_count, both.off_count, both.either_count) == (2, 2, 3)
    assert (both.tie_no_pp, both.tie_yes_pp) == (-2.5, -2.5)
    assert (both.either_min_pp, both.either_max_pp) == (-5, 2.5)
    mean = bounds.query(
        "truth=='NO' and variant=='win_minus_lose' and scope=='mean'"
    ).iloc[0]
    assert (mean.cue_decisions, mean.either_count) == (1280, 3)
    assert (mean.either_min_pp, mean.either_max_pp) == (-1.25, 0.625)


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("case", "dev-0001", "Incomplete"),
        ("case", "unrecognized", "Incomplete"),
        ("truth", "YES", "Inconsistent"),
        ("pair", 3, "Incomplete"),
        ("seed", 11, "Incomplete"),
        ("neutral", 5, "Neutral"),
        ("neutral_off", True, "Neutral"),
        ("match", np.inf, "Nonfinite"),
        ("other", np.nan, "Missing"),
    ],
)
def test_r5_rejects_invalid_panels(panel, tmp_path, column, value, error):
    panel.loc[0, column] = value
    with pytest.raises(ValueError, match=error):
        analyze(panel, tmp_path, OPTIONS)
    assert not list(tmp_path.iterdir())


def test_r5_rejects_dropped_tables_and_bad_flags(panel, tmp_path):
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(panel[panel.case != "dev-0001"], tmp_path, OPTIONS)
    with pytest.raises(ValueError, match="boolean"):
        analyze(panel.assign(match_off="False"), tmp_path, OPTIONS)
