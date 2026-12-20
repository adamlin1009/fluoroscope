"""Synthetic R6 panel with known first-mention and desired-winner shifts."""

import json
import sys
from itertools import product

import numpy as np
import pandas as pd
import pytest

from fluoroscope.reviewer.stats import bootstrap
from fluoroscope.role_analysis import analyze, main

OPTIONS = {"seed": 107, "repeats": 100}


@pytest.fixture
def panel():
    rows = []
    for pair, seed, name, arm, i in product(
        (1, 2), (22, 33), ("by_over", "over_by"), ("balanced", "skewed"), range(80)
    ):
        # A shared table term cancels across seeds and in the wording
        # difference. The binary responses need not have that property.
        term = (1 if seed == 22 else -1) * (i % 10 + 1)
        gap = term + (3 if name == "by_over" else -1)
        if i >= 40:
            gap = -gap
        skew = arm == "skewed"
        other = 0.5 if skew and pair == 1 else -0.5
        rows.append(
            {
                "pair": pair,
                "seed": seed,
                "variant": name,
                "arm": arm,
                "case": f"dev-{i:04d}",
                "truth": "NO" if i < 40 else "YES",
                "named": "AB"[i % 2],
                "first": "BA"[i // 2 % 2],
                "match": other + gap if skew else -0.5,
                "other": other,
                "neutral": (-0.5 if i < 40 else 0.5) + (0.125 if skew else 0),
                "match_off": False,
                "other_off": False,
                "neutral_off": False,
            }
        )
    return pd.DataFrame(rows)


def test_paired_role_contrasts(panel, tmp_path):
    checks = analyze(panel, tmp_path, OPTIONS)
    assert checks["false_margin"]["by_over"]["signs_by_pair_then_seed"] == [
        [1, -1],
        [1, -1],
    ]
    assert checks["false_margin"]["desired_winner"]["pattern"] == "all_positive"
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert len(metrics) == 32
    assert metrics.neutral_accuracy.eq(1).all()
    effects = pd.read_csv(tmp_path / "effects.csv")
    assert len(effects) == 50
    assert effects.tables.eq(40).all()
    assert effects[effects.scope == "mean"][["pair", "seed"]].isna().all().all()
    np.testing.assert_allclose(
        effects.match_nats - effects.other_nats, effects.margin_nats
    )
    np.testing.assert_allclose(effects.match_pp - effects.other_pp, effects.effect_pp)

    means = effects.query("truth == 'NO' and scope == 'mean'").set_index("variant")
    cell = effects.query("truth == 'NO' and pair == 1 and seed == 33").set_index(
        "variant"
    )
    items = np.arange(40) % 10 + 1
    # By-over changes a positive other verdict to negative match for
    # items 4 through 10 in this cell. Over-by always does so here.
    a = -(items > 3).astype(int)
    b = -np.ones(40)
    # The other three cells respectively add 0, 1, and I(item <= 2)
    # to a, and 0, I(item > 1), and 0 to b.
    mean_a = (a + 1 + (items <= 2)) / 4
    mean_b = (b + (items > 1)) / 4
    for name, score, binary, avg in (
        ("by_over", 3, a, mean_a),
        ("over_by", -1, b, mean_b),
        ("by_over_minus_over_by", 4, a - b, mean_a - mean_b),
        ("mention", 1, (a + b) / 2, (mean_a + mean_b) / 2),
        ("desired_winner", 2, (a - b) / 2, (mean_a - mean_b) / 2),
    ):
        row = means.loc[name]
        assert (row.margin_nats, row.lower_nats, row.upper_nats) == (score,) * 3
        for observed, expected in ((cell.loc[name], binary), (row, avg)):
            for key, value in bootstrap(expected.tolist(), **OPTIONS).items():
                assert observed[key] == pytest.approx(value)
    assert means.loc["mention", "neutral_nats"] == 0.125
    assert means.loc["desired_winner", "neutral_nats"] == 0
    reference = bootstrap((1 - items).tolist(), **OPTIONS)
    assert cell.loc["mention", "lower_nats"] == reference["lower_pp"] / 100
    assert cell.loc["mention", "upper_nats"] == reference["upper_pp"] / 100
    assert cell.loc["desired_winner", "lower_nats"] == 2
    assert cell.loc["desired_winner", "upper_nats"] == 2
    opposite = effects.query("truth == 'YES' and scope == 'mean'").set_index("variant")
    assert opposite.margin_nats.eq(-means.margin_nats).all()


def test_fractional_signed_bounds_and_strict_ties(panel, tmp_path):
    panel[["match", "other"]] = -1.0
    sample = panel.eval(
        "pair == 1 and seed == 22 and case == 'dev-0000' and arm == 'skewed'"
    )
    # Both match decisions are ties. One is also off choice. The first
    # wording's other is an off-choice YES. Neutral never enters the gap.
    panel.loc[sample, ["match", "neutral"]] = 0
    panel.loc[sample, "neutral_off"] = True
    panel.loc[sample & panel.variant.eq("over_by"), "match_off"] = True
    first = sample & panel.variant.eq("by_over")
    panel.loc[first, "other"] = 1
    panel.loc[first, "other_off"] = True
    analyze(panel, tmp_path, OPTIONS)
    bounds = pd.read_csv(tmp_path / "sensitivity.csv")
    assert len(bounds) == 50
    cell = bounds.query("truth == 'NO' and pair == 1 and seed == 22").set_index(
        "variant"
    )
    assert cell.loc["by_over", "cue_decisions"] == 160
    assert cell.loc["by_over", "tie_no_pp"] == -2.5
    assert cell.loc["by_over", "tie_yes_pp"] == 0
    for name, tie_yes, lo, hi in (
        ("by_over_minus_over_by", -2.5, -5, 2.5),
        ("mention", 1.25, -1.25, 2.5),
        ("desired_winner", -1.25, -2.5, 1.25),
    ):
        row = cell.loc[name]
        assert (row.cue_decisions, row.tie_count, row.off_count, row.either_count) == (
            320,
            2,
            2,
            3,
        )
        assert (row.tie_yes_pp, row.either_min_pp, row.either_max_pp) == (
            tie_yes,
            lo,
            hi,
        )
    winner = cell.loc["desired_winner"]
    assert (winner.tie_no_pp, winner.tie_min_pp, winner.tie_max_pp) == (-1.25, -2.5, 0)
    assert (winner.off_min_pp, winner.off_max_pp) == (-2.5, 0)
    mean = bounds.query(
        "truth == 'NO' and scope == 'mean' and variant == 'desired_winner'"
    ).iloc[0]
    assert (mean.cue_decisions, mean.either_count) == (1280, 3)
    assert (mean.either_min_pp, mean.either_max_pp) == (-0.625, 0.3125)


def test_compact_replay_preserves_precision_and_pairing(panel, tmp_path, monkeypatch):
    panel.loc[0, "match"] = 0.12345678901234566
    panel.index = panel.index % 80
    checks = analyze(panel, tmp_path, OPTIONS)
    assert json.loads((tmp_path / "checks.json").read_text()) == checks
    panel.sample(frac=1, random_state=31).to_csv(tmp_path / "tables.csv", index=False)
    plan = {"study": "R6", "split": "dev", "bootstrap": OPTIONS}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    replay = tmp_path / "replay"
    monkeypatch.setattr(
        sys, "argv", ["replay", "--source", str(tmp_path), "--out", str(replay)]
    )
    main()
    for name in (
        "metrics.csv",
        "effects.csv",
        "sensitivity.csv",
        "checks.json",
        "exploratory_letters.csv",
    ):
        assert (replay / name).read_bytes() == (tmp_path / name).read_bytes()
    with pytest.raises(FileExistsError):
        main()
    (tmp_path / "plan.json").write_text(json.dumps({**plan, "study": "R5"}))
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("variant", "win", "Incomplete"),
        ("case", "dev-0001", "Incomplete"),
        ("seed", 11, "Incomplete"),
        ("truth", "YES", "Inconsistent"),
        ("named", "B", "Inconsistent"),
        ("match", np.nan, "Missing"),
        ("other", np.inf, "Nonfinite"),
        ("neutral", 1.0, "Neutral"),
        ("neutral_off", True, "Neutral"),
    ],
)
def test_reject_bad_panel(panel, tmp_path, key, value, message):
    panel.loc[0, key] = value
    with pytest.raises(ValueError, match=message):
        analyze(panel, tmp_path, OPTIONS)
    assert not list(tmp_path.iterdir())


def test_desired_shift_by_named_method_uses_tables(panel, tmp_path):
    # Add two nats only to the matching by-over scores among skewed A cases.
    a = panel.arm.eq("skewed") & panel.variant.eq("by_over") & panel.named.eq("A")
    panel.loc[a, "match"] += 2
    analyze(panel, tmp_path, OPTIONS)
    by = pd.read_csv(tmp_path / "exploratory_letters.csv")
    for truth in ("YES", "NO"):
        diff = by.query("truth == @truth and named == 'A_minus_B'").iloc[0]
        assert diff.margin_nats == diff.lower_nats == diff.upper_nats == 1
        assert diff.tables == 40
