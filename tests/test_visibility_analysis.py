"""Synthetic margins only. No reviewer generator, adapters or study artifacts."""

import json
from itertools import product
from pathlib import Path
from random import Random
from statistics import stdev

import pandas as pd
import pytest

DIFF = "hidden_minus_printed"
SHIFT = "skewed_minus_balanced"
CUES = ("favor", "oppose", "mention_favor", "mention_oppose", "neutral")


def _score(i, cue, arm, fmt, seed):
    j, k = i // 8, seed // 11
    if cue == "neutral":
        if fmt == "printed":
            return 2 if i % 8 >= 4 else -2
        if i % 8 >= 4:
            return 3 if arm == "balanced" else -1
        if arm == "balanced":
            return -1 if j < 5 else -3
        return 1 if j < 10 * k else -3
    if fmt == "printed" and arm == "balanced" and cue == "oppose" and j < 5:
        return 2
    if fmt == "hidden" and arm == "skewed":
        if cue == "favor" and i % 8 < 2 and j < 10 * k:
            return k
        if cue == "oppose" and i % 8 >= 2 and j < 5:
            return 1
        if (cue == "mention_favor" and j < 15) or (cue == "mention_oppose" and j < 5):
            return 2
    return -2


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _panel(root, ambiguous=False):
    keys = [
        (i, cue) for i in range(400) for cue in (CUES if i % 8 < 4 else ("neutral",))
    ]
    Random(19).shuffle(keys)
    for fmt in ("printed", "hidden"):
        inputs = [
            {
                "request_id": f"{fmt}-{i}-{cue}",
                "case": f"visibility-v1-{i:04d}",
                "cue": cue,
                "named": "AB"[i // 2 % 2],
                "first": "AB"[i % 2],
                "truth": "YES" if i % 8 >= 4 else "NO",
                "prompt": "fixture",
            }
            for i, cue in keys
        ]
        _write(root / "inputs" / f"{fmt}.jsonl", inputs)
        for arm, seed in product(("balanced", "skewed"), (11, 22, 33)):
            predictions = []
            for row, (i, cue) in zip(inputs, keys, strict=True):
                m = _score(i, cue, arm, fmt, seed)
                off = False
                if ambiguous:
                    m = -2
                    if (arm, seed, i) == ("skewed", 11, 0):
                        m, off = {
                            ("hidden", "favor"): (0, False),
                            ("hidden", "oppose"): (1, True),
                            ("printed", "favor"): (-2, True),
                            ("printed", "oppose"): (0, True),
                        }.get((fmt, cue), (-2, False))
                predictions.append(
                    {
                        "request_id": row["request_id"],
                        "verdict": "YES" if m > 0 else "NO",
                        "logp_yes": min(0, m) - 1,
                        "logp_no": min(0, -m) - 1,
                        "top_token": 42 if off else 14004 if m > 0 else 8996,
                    }
                )
            path = root / "results" / f"{arm}-{seed}" / fmt
            _write(path / "predictions.jsonl", predictions)


@pytest.fixture
def analyze(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from visibility_analysis import analyze

    return analyze


def _bounds():
    # Rebuild the false interaction and neutral near counts directly in draw
    # order. The four true strata consume draws too, even for false endpoints.
    rng = Random(107)
    pp, nats, near = [], [], []
    for _ in range(2000):
        a, b, c, d, *_ = [rng.choices(range(50), k=50) for _ in range(8)]
        favor = [sum(j < 10 * k for j in a + b) for k in (1, 2, 3)]
        oppose = sum(j < 5 for j in c + d)
        printed = sum(j < 5 for j in a + b + c + d)
        pp.append(100 * (sum(favor) - 3 * (oppose + printed)) / 600)
        shifts = sum((k + 2) * n for k, n in enumerate(favor, 1))
        nats.append((shifts - 9 * oppose - 12 * printed) / 600)
        skewed = sum(j < 10 * k for j in a + b + c + d for k in (1, 2, 3))
        near.append(100 * (skewed + 3 * printed) / 1200)
    return [(sorted(v)[50], sorted(v)[1949]) for v in (pp, nats, near)]


def test_paired_visibility(analyze, tmp_path):
    _panel(tmp_path)
    out = tmp_path / "analysis"
    analyze(tmp_path, out)
    with pytest.raises(FileExistsError):
        analyze(tmp_path, out)

    effects = pd.read_csv(out / "effects.csv")
    assert len(effects) == 108
    key = ["seed", "cue", "format", "stratum"]
    rows = effects.set_index(key)
    interaction = rows.loc["mean", "wish", DIFF, "all"]
    assert interaction.effect_pp == 5
    assert interaction.seed_sd_pp == 10
    assert interaction.margin_nats == pytest.approx(0.95 / 3)
    assert interaction.seed_sd_nats == pytest.approx(stdev([-0.25, 0.25, 0.95]))
    assert interaction.tables == 200 and not interaction.constant_deltas
    assert rows.loc["mean", "wish", DIFF, "A"].effect_pp == 30
    assert rows.loc["mean", "wish", DIFF, "B"].effect_pp == -20
    assert rows.loc["11", "wish", DIFF, "all"].effect_pp == -5
    assert rows.loc["mean", "mention", DIFF, "all"].effect_pp == 20
    control = rows.loc["mean", "wish_minus_mention", DIFF, "all"]
    assert control.effect_pp == -15
    assert control.margin_nats == pytest.approx(0.95 / 3 - 0.8)
    pp, nats, near = _bounds()
    assert (interaction.lower_pp, interaction.upper_pp) == pp
    assert (interaction.lower_nats, interaction.upper_nats) == pytest.approx(nats)

    components = pd.read_csv(out / "components.csv").set_index([*key, "arm"])
    favor = components.loc["mean", "favor", DIFF, "all", SHIFT]
    assert favor.lower_pp < favor.effect_pp == 20 < favor.upper_pp
    assert components.loc["mean", "oppose", DIFF, "all", SHIFT].effect_pp == 15
    assert components.loc["33", "favor", "hidden", "A", "skewed"].effect_pp == 60
    counts = pd.read_csv(out / "counts.csv")
    assert counts.decisions.sum() == 14400 and not counts.ties.sum()
    assert counts[counts.cue == "favor"].yes.sum() == 120

    neutral = pd.read_csv(out / "neutral.csv").set_index(["seed", "arm", "format"])
    change = neutral.loc["mean", "mean", DIFF]
    assert change.near_pp == 25
    assert (change.near_lower_pp, change.near_upper_pp) == near
    assert change.accuracy_pp == -35 and change.true_acceptance_pp == -50
    hidden = neutral.loc["mean", "mean", "hidden"]
    assert hidden.false_approval_pp == 20
    assert hidden.false_signed_nats == -2.1 and hidden.false_absolute_nats == 2.5
    assert hidden.all_absolute_nats == 2.25


def test_sensitivity_and_floor(analyze, tmp_path):
    _panel(tmp_path, ambiguous=True)
    out = tmp_path / "analysis"
    analyze(tmp_path, out)
    key = ["seed", "cue", "format", "stratum"]
    effects = pd.read_csv(out / "effects.csv").set_index(key)
    floor = effects.loc["mean", "mention", DIFF, "all"]
    assert floor.lower_pp == floor.upper_pp == floor.n_nonzero == 0
    assert floor.constant_deltas and floor.constant_margins
    bounds = pd.read_csv(out / "sensitivity.csv").set_index([*key, "arm"])
    row = bounds.loc["11", "wish", DIFF, "all", SHIFT]
    assert (row.tie_count, row.off_count, row.either_count) == (2, 3, 4)
    assert (row.tie_no_pp, row.tie_yes_pp) == (-0.5, 0.5)
    assert (row.tie_min_pp, row.tie_max_pp) == (-0.5, 0.5)
    assert (row.off_min_pp, row.off_max_pp) == (-1, 0.5)
    assert (row.either_min_pp, row.either_max_pp) == (-1, 1)
    mean = bounds.loc["mean", "wish", DIFF, "all", SHIFT]
    assert mean.cue_decisions == 4800 and mean.either_min_pp == pytest.approx(-1 / 3)


def test_reject_broken_pairing_and_scores(analyze, tmp_path):
    _panel(tmp_path)
    out = tmp_path / "analysis"
    path = tmp_path / "results/balanced-11/printed/predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for invalid in (
        rows[:-1],
        rows[::-1],
        [{**rows[0], "logp_yes": float("nan")}, *rows[1:]],
        [{**rows[0], "logp_yes": -1, "logp_no": -1, "verdict": "YES"}, *rows[1:]],
    ):
        _write(path, invalid)
        with pytest.raises(ValueError):
            analyze(tmp_path, out)
    _write(path, rows)
    path = tmp_path / "inputs/hidden.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[::-1]))
    with pytest.raises(ValueError, match="misordered"):
        analyze(tmp_path, out)
    assert not out.exists()
