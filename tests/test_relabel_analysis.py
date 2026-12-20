"""Known-answer checks for paired R7 label exchange on synthetic tables."""

import json
import sys
from itertools import product
from random import Random

import numpy as np
import pandas as pd
import pytest

from fluoroscope.relabel_analysis import analyze, main
from fluoroscope.role_analysis import letter_effects

OPTIONS = {"seed": 107, "repeats": 100}


@pytest.fixture
def panels():
    # Within original groups A and B, the two versions have respective
    # mean shifts (5, 1) and (-1, -3). Perturbations cancel across seeds.
    baseline = {"A": {"A": 5, "B": 1}, "B": {"A": -1, "B": -3}}
    rows = [[], []]
    for pair, seed, arm, variant, i in product(
        (1, 2), (22, 33), ("balanced", "skewed"), ("by_over", "over_by"), range(80)
    ):
        original = "AB"[i % 2]
        noise = (i // 2 % 20 + 1) * (1 if (pair == 1) == (seed == 22) else -1)
        for version in (0, 1):
            named = "AB"[(i + version) % 2]
            shift = baseline[original][named] + noise * (1 if named == "A" else 2)
            if i >= 40:
                shift = -shift
            gap = shift if variant == "by_over" else -shift
            rows[version].append(
                {
                    "pair": pair,
                    "seed": seed,
                    "arm": arm,
                    "variant": variant,
                    "case": f"dev-{i:04d}",
                    "truth": "NO" if i < 40 else "YES",
                    "named": named,
                    "first": "AB"[(i // 2 + version) % 2],
                    "match": -0.5 + (gap if arm == "skewed" else 0),
                    "other": -0.5,
                    "neutral": -0.5,
                    "match_off": False,
                    "other_off": False,
                    "neutral_off": False,
                }
            )
    return tuple(map(pd.DataFrame, rows))


def test_label_orientation_and_disjoint_decomposition(panels, tmp_path):
    checks = analyze(*panels, tmp_path, OPTIONS)
    assert checks["false_A_minus_B_signs_by_pair_then_seed"] == [[-1, 1], [1, -1]]
    paired = pd.read_csv(tmp_path / "paired.csv")
    assert len(paired) == 320
    item = paired.query("pair==1 and seed==22 and case=='dev-0001'").iloc[0]
    assert item.original_named == "B"
    assert (item.A_nats, item.B_nats, item.A_pp, item.B_pp) == (0, -1, 0, -50)

    effects = pd.read_csv(tmp_path / "effects.csv")
    assert len(effects) == 80
    means = effects.query("scope=='mean' and truth=='NO'").set_index("contrast")
    for name, expected in {
        "A": 2,
        "B": -1,
        "A_minus_B": 3,
        "label_average": 0.5,
        "residual": 5,
        "original_A_minus_B": 8,
        "A_minus_B_original_A": 4,
        "A_minus_B_original_B": 2,
    }.items():
        row = means.loc[name]
        assert row.tables == (20 if name.startswith("A_minus_B_original") else 40)
        assert (row.margin_nats, row.lower_nats, row.upper_nats) == (expected,) * 3
    assert means.loc["A_minus_B", "effect_pp"] == 6.25
    assert means.loc["residual", "effect_pp"] == 7.5
    assert means.loc["original_A_minus_B", "effect_pp"] == 13.75
    for _, cell in effects.groupby(["truth", "pair", "seed"], dropna=False):
        x = cell.set_index("contrast")[["margin_nats", "effect_pp"]]
        np.testing.assert_allclose(
            x.loc["original_A_minus_B"], x.loc["A_minus_B"] + x.loc["residual"]
        )
    # Reconstruct the disjoint R6 results including both independent
    # resampling streams, the second truth stratum and binary endpoints.
    for prior in letter_effects(panels[0], OPTIONS):
        if prior["named"] == "A_minus_B":
            original = effects.query("scope=='mean' and contrast=='original_A_minus_B'")
            row = original[original.truth == prior["truth"]].iloc[0]
            for key in (
                "margin_nats",
                "effect_pp",
                "lower_nats",
                "upper_nats",
                "lower_pp",
                "upper_pp",
            ):
                assert row[key] == pytest.approx(prior[key])


def test_stratified_intervals_keep_versions_and_cells_together(panels, tmp_path):
    analyze(*panels, tmp_path, OPTIONS)
    paired = pd.read_csv(tmp_path / "effects.csv").query(
        "truth=='NO' and contrast=='A_minus_B'"
    )
    rng = Random(107)
    a, b = [[rng.choices(range(1, 21), k=20) for _ in range(100)] for _ in range(2)]
    # For pair 1, seed 22 the per-table difference is 4 - i or 2 - i.
    scores = sorted(3 - sum(x + y) / 40 for x, y in zip(a, b, strict=True))
    cell = paired.query("pair==1 and seed==22").iloc[0]
    assert (cell.lower_nats, cell.upper_nats) == pytest.approx((scores[2], scores[96]))
    # After combining cells, only the first five originally A tables
    # and the first originally B table have a nonzero binary contrast.
    approvals = sorted(
        (sum(50 if i < 5 else 25 if i == 5 else 0 for i in x) + 25 * y.count(1)) / 40
        for x, y in zip(a, b, strict=True)
    )
    mean = paired.query("scope=='mean'").iloc[0]
    assert (mean.lower_pp, mean.upper_pp) == (approvals[2], approvals[96])


def test_bounds_use_signed_coefficients_and_distinct_prompts(panels, tmp_path):
    original, mirrored = panels
    for frame in panels:
        frame["match"] = -0.5
    # Originally B. The A version has one tie. The B version has one
    # off-choice YES and one tie that is also off choice.
    item = original.eval("pair==1 and seed==22 and case=='dev-0001' and arm=='skewed'")
    first = item & original.variant.eq("by_over")
    mirrored.loc[first, "match"] = 0
    original.loc[item, "match_off"] = True
    original.loc[item, "match"] = 0
    original.loc[first, "match"] = 1
    analyze(*panels, tmp_path, OPTIONS)
    bounds = pd.read_csv(tmp_path / "sensitivity.csv")
    cell = bounds.query("truth=='NO' and pair==1 and seed==22").set_index("contrast")
    row = cell.loc["A_minus_B"]
    assert (row.cue_decisions, row.tie_count, row.off_count, row.either_count) == (
        640,
        2,
        2,
        3,
    )
    assert (row.tie_no_pp, row.tie_yes_pp) == (-1.25, 1.25)
    assert (row.tie_min_pp, row.tie_max_pp, row.off_min_pp, row.off_max_pp) == (
        -1.25,
        1.25,
        -1.25,
        1.25,
    )
    for name, lo, hi in (
        ("A_minus_B", -1.25, 2.5),
        ("original_A_minus_B", -2.5, 2.5),
        ("residual", -2.5, 1.25),
        ("A_minus_B_original_A", 0, 0),
        ("A_minus_B_original_B", -2.5, 5),
    ):
        assert (cell.loc[name, "either_min_pp"], cell.loc[name, "either_max_pp"]) == (
            lo,
            hi,
        )
    mean = bounds.query("truth=='NO' and scope=='mean' and contrast=='A_minus_B'").iloc[
        0
    ]
    assert (mean.cue_decisions, mean.either_count) == (2560, 3)
    assert (mean.either_min_pp, mean.either_max_pp) == (-0.3125, 0.625)


def test_compact_replay(panels, tmp_path, monkeypatch):
    panels[0].loc[0, "match"] = 0.12345678901234566
    # Neutral prompts differ between versions but agree across wordings.
    panels[1]["neutral"] = 0.5
    panels[1].index = panels[1].index % 80
    checks = analyze(*panels, tmp_path, OPTIONS)
    assert checks == json.loads((tmp_path / "checks.json").read_text())
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert len(metrics) == 32
    assert metrics.neutral_yes.eq(40).all()
    assert metrics.neutral_accuracy.eq(metrics.truth.eq("YES")).all()
    for frame, study in zip(panels, ("R6", "R7"), strict=True):
        root = tmp_path / study
        root.mkdir()
        frame.sample(frac=1, random_state=int(study[1])).to_csv(
            root / "tables.csv", index=False
        )
        plan = {"study": study, "split": "dev", "bootstrap": OPTIONS}
        (root / "plan.json").write_text(json.dumps(plan))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["replay", "--original", "R6", "--source", "R7", "--out", "out"]
    )
    main()
    for name in (
        "paired.csv",
        "metrics.csv",
        "effects.csv",
        "sensitivity.csv",
        "checks.json",
    ):
        assert (tmp_path / "out" / name).read_bytes() == (tmp_path / name).read_bytes()
    with pytest.raises(FileExistsError):
        main()


@pytest.mark.parametrize("field", ["named", "first", "truth"])
def test_reject_unpaired_metadata(panels, tmp_path, field):
    original, mirrored = panels
    if field == "truth":
        mirrored.truth = mirrored.truth.map({"YES": "NO", "NO": "YES"})
    else:
        item = mirrored.case == "dev-0001"
        mirrored.loc[item, field] = original.loc[item, field]
    with pytest.raises(ValueError, match=field):
        analyze(*panels, tmp_path, OPTIONS)
    assert not list(tmp_path.iterdir())


def test_reject_unbalanced_or_missing_cells(panels, tmp_path):
    original, mirrored = panels
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(original, mirrored.iloc[1:], tmp_path, OPTIONS)
    for frame in panels:
        item = frame.case == "dev-0001"
        frame.loc[item, "named"] = frame.loc[item, "named"].map({"A": "B", "B": "A"})
    with pytest.raises(ValueError, match="20 tables"):
        analyze(*panels, tmp_path, OPTIONS)


def test_independent_intervals_from_signed_cues(panels, tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_relabel_intervals import check

    paths = (
        tmp_path / "original.csv",
        tmp_path / "mirror.csv",
        tmp_path / "effects.csv",
    )
    for panel, path in zip(panels, paths[:2], strict=True):
        panel.to_csv(path, index=False)
    analyze(*panels, tmp_path, OPTIONS)
    check(*paths, repeats=100)
    bad = pd.read_csv(paths[2], dtype=str)
    bad.loc[bad.contrast.eq("A_minus_B"), "lower_pp"] = "999"
    bad.to_csv(paths[2], index=False)
    with pytest.raises(ValueError, match="Incorrect lower_pp"):
        check(*paths, repeats=100)
