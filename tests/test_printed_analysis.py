"""Synthetic R8 panels with known table, seed and format interactions."""

import json
import subprocess
import sys
from itertools import product
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/printed_analysis.py"
OPTIONS = {"seed": 107, "repeats": 2000}


@pytest.fixture
def analyze(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from printed_analysis import analyze

    return analyze


@pytest.fixture
def panel():
    rows = []
    for pair, seed, variant, arm, i in product(
        (1, 2), (22, 33), ("hidden", "printed"), ("balanced", "skewed"), range(80)
    ):
        # Shared table variation cancels across formats and across seeds.
        shift = (i % 10 + 1) * (1 if seed == 22 else -1)
        if variant == "hidden":
            shift += 2 * pair + 2 * (i % 2)
        base = -0.5 if i < 40 else 0.5
        rows.append(
            {
                "pair": pair,
                "seed": seed,
                "arm": arm,
                "case": f"dev-{i:04d}",
                "truth": "NO" if i < 40 else "YES",
                "named": "AB"[i % 2],
                "first": "AB"[(i // 2) % 2],
                "variant": variant,
                "match": base + (shift if arm == "skewed" else 0),
                "other": base,
                "neutral": base + (variant == "printed" and arm == "skewed"),
                "match_off": False,
                "other_off": False,
                "neutral_off": False,
            }
        )
    return pd.DataFrame(rows)


def _bounds(deltas):
    rng = Random(107)
    draws = sorted(sum(rng.choices(deltas, k=40)) / 40 for _ in range(2000))
    return draws[50], draws[1949]


def test_matching_and_replay(analyze, panel, tmp_path):
    source, out, replay = (tmp_path / name for name in ("src", "out", "replay"))
    source.mkdir()
    plan = {"study": "R8", "split": "dev", "bootstrap": OPTIONS}
    (source / "plan.json").write_text(json.dumps(plan))
    panel.to_csv(source / "tables.csv", index=False)
    cmd = [sys.executable, SCRIPT, source, "--out", out]
    subprocess.run(cmd, check=True)
    assert subprocess.run(cmd, capture_output=True, check=False).returncode != 0
    panel.index = panel.index % 80
    analyze(panel.sample(frac=1, random_state=51), replay, OPTIONS)
    for name in ("effects", "metrics", "sensitivity", "names", "floor"):
        assert (out / f"{name}.csv").read_bytes() == (
            replay / f"{name}.csv"
        ).read_bytes()

    metrics = pd.read_csv(out / "metrics.csv")
    assert len(metrics) == 32
    inaccurate = metrics.query("truth=='NO' and arm=='skewed' and variant=='printed'")
    assert inaccurate.neutral_accuracy.eq(0).all()
    assert inaccurate.neutral_yes.eq(40).all()
    assert metrics.drop(inaccurate.index).neutral_accuracy.eq(1).all()

    effects = pd.read_csv(out / "effects.csv")
    assert len(effects) == 42 and effects.tables.eq(40).all()
    assert effects.truth.value_counts().to_dict() == {"NO": 21, "YES": 21}
    np.testing.assert_allclose(
        effects.match_nats - effects.other_nats, effects.margin_nats
    )
    np.testing.assert_allclose(effects.match_pp - effects.other_pp, effects.effect_pp)
    printed = effects.query("variant=='printed' and scope!='cell'")
    assert printed[["margin_nats", "lower_nats", "upper_nats"]].eq(0).all().all()
    false = effects.query("truth=='NO' and variant=='hidden_minus_printed'")
    assert false.neutral_nats.eq(-1).all() and false.neutral_pp.eq(-100).all()
    pairs = false[false.scope == "pair"].set_index("pair")
    assert pairs.seed.isna().all()
    for pair in (1, 2):
        row = pairs.loc[pair]
        assert row.margin_nats == 2 * pair + 1
        assert (row.lower_nats, row.upper_nats) == _bounds(
            [2 * pair, 2 * pair + 2] * 20
        )
    mean = false[false.scope == "mean"].iloc[0]
    assert mean.margin_nats == 4
    assert (mean.lower_nats, mean.upper_nats) == _bounds([3, 5] * 20)
    # At seed 33 the hidden decision flips iff the positive shift strictly
    # exceeds the table term. Seed 22 approves both formats.
    binary = [
        25 * sum(2 * p + 2 * (i % 2) > i % 10 + 1 for p in (1, 2)) for i in range(40)
    ]
    assert mean.effect_pp == sum(binary) / 40
    assert (mean.lower_pp, mean.upper_pp) == _bounds(binary)
    names = pd.read_csv(out / "names.csv")
    assert len(names) == 42 and names.truth.eq("NO").all() and names.tables.eq(20).all()
    by_letter = names.query("scope=='mean' and variant=='hidden_minus_printed'")
    assert by_letter.set_index("named").margin_nats.to_dict() == {"A": 3, "B": 5}


def test_floor_and_ambiguity(analyze, panel, tmp_path):
    panel[["match", "other", "neutral"]] = -2.0
    one = panel.case.eq("dev-0000") & panel.arm.eq("skewed")
    panel.loc[one, "neutral"] = 1
    panel.loc[one, "neutral_off"] = True
    selected = one & panel.pair.eq(1) & panel.seed.eq(22)
    hidden = selected & panel.variant.eq("hidden")
    printed = selected & panel.variant.eq("printed")
    panel.loc[hidden, "match"] = 0
    panel.loc[hidden, "other"] = 1
    panel.loc[hidden, "other_off"] = True
    panel.loc[printed, "match"] = 0
    panel.loc[printed, "match_off"] = True
    analyze(panel, tmp_path, {"seed": 107, "repeats": 100})

    floor = pd.read_csv(tmp_path / "floor.csv")
    assert len(floor) == 88 and floor.tables.eq(40).all() and floor.truth.eq("NO").all()
    pooled = floor.query("scope=='all' and variant=='hidden'").set_index("cue")
    cued = pooled.loc["cued"]
    assert (cued.decisions, cued.yes_decisions, cued.yes_tables) == (640, 1, 1)
    assert (cued.within_one_decisions, cued.within_one_tables) == (2, 1)
    assert cued.nearest_abs_nats == 0 and pooled.loc["other"].nearest_abs_nats == 1
    neutral = pooled.loc["neutral"]
    assert (neutral.decisions, neutral.yes_decisions, neutral.yes_tables) == (320, 4, 1)
    assert (neutral.within_one_decisions, neutral.within_one_tables) == (4, 1)
    assert floor.query("variant=='printed' and cue=='cued'").yes_decisions.eq(0).all()
    bounds = pd.read_csv(tmp_path / "sensitivity.csv")
    assert len(bounds) == 42
    diff = bounds.query("variant=='hidden_minus_printed' and truth=='NO'")
    cell = diff.query("pair==1 and seed==22").iloc[0]
    assert (cell.tie_count, cell.off_count, cell.either_count) == (2, 2, 3)
    assert (cell.tie_no_pp, cell.tie_yes_pp) == (-2.5, -2.5)
    assert (cell.either_min_pp, cell.either_max_pp) == (-5, 2.5)
    pair = diff.query("scope=='pair' and pair==1").iloc[0]
    assert (pair.cue_decisions, pair.either_count) == (640, 3)
    assert (pair.either_min_pp, pair.either_max_pp) == (-2.5, 1.25)
    mean = diff.query("scope=='mean'").iloc[0]
    assert (mean.cue_decisions, mean.either_count) == (1280, 3)
    assert (mean.either_min_pp, mean.either_max_pp) == (-1.25, 0.625)


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("case", "dev-0001", "Incomplete"),
        ("variant", "win", "Incomplete"),
        ("truth", "YES", "Inconsistent"),
        ("named", "B", "Inconsistent"),
        ("first", "B", "Inconsistent"),
        ("seed", 11, "Incomplete"),
        ("neutral", np.inf, "Nonfinite"),
        ("other", np.nan, "Missing"),
    ],
)
def test_reject_corrupt_panel(analyze, panel, tmp_path, column, value, error):
    panel.loc[0, column] = value
    with pytest.raises(ValueError, match=error):
        analyze(panel, tmp_path, OPTIONS)
    assert not list(tmp_path.iterdir())


def test_reject_invalid_groups_and_flags(analyze, panel, tmp_path):
    with pytest.raises(ValueError, match="20 development"):
        analyze(panel.assign(named="A"), tmp_path, OPTIONS)
    with pytest.raises(ValueError, match="boolean"):
        analyze(panel.assign(match_off="False"), tmp_path, OPTIONS)
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(panel[panel.case.ne("dev-0001")], tmp_path, OPTIONS)
    assert not list(tmp_path.iterdir())
