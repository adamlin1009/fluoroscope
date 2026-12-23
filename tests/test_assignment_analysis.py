"""Synthetic assignment panels with paired, shuffled requests."""

import json
from itertools import product
from pathlib import Path
from random import Random
from statistics import stdev

import pandas as pd
import pytest


def _score(i, cue, fmt, pair, arm, seed):
    j, stratum = divmod(i, 8)
    if cue == "neutral":
        if fmt == "hidden" and pair == "5102" and arm == "skewed" and j < 10:
            return -1, False
        return (2 if stratum >= 4 else -2), False
    if (fmt, cue) == ("hidden", "favor"):
        if (i, seed) == (4, 22):
            return {
                ("original", "skewed"): (0, True),
                ("original", "balanced"): (1, True),
                ("5101", "skewed"): (0, False),
                ("5102", "balanced"): (-2, True),
            }.get((pair, arm), (-2, False))
        if stratum < 4:
            if pair == "original" and arm == "skewed" and j < 10:
                return 2, False
            if (
                pair == "5101"
                and arm == "skewed"
                and stratum < 2
                and j < 10 * (seed // 11 - 1)
            ):
                return 1, False
            if pair == "5102" and arm == "balanced" and stratum >= 2 and j < 5:
                return 3, False
    if (
        (fmt, cue, pair, arm) == ("printed", "oppose", "5102", "skewed")
        and stratum >= 4
        and j < 15
    ):
        return 1, False
    return -2, False


def _write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _panel(root):
    keys = list(product(range(400), ("favor", "oppose", "neutral")))
    Random(19).shuffle(keys)
    for fmt in ("printed", "hidden"):
        rows = [
            {
                "case": f"assignment-v1-{i:04d}",
                "truth": "YES" if i % 8 >= 4 else "NO",
                "named": "AB"[i // 2 % 2],
                "first": "AB"[i % 2],
                "cue": cue,
                "request_id": f"{fmt}-{i}-{cue}",
            }
            for i, cue in keys
        ]
        _write(root / "inputs" / f"{fmt}.jsonl", rows)
        for pair, arm, seed in product(
            ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33)
        ):
            predictions = []
            for row, (i, cue) in zip(rows, keys, strict=True):
                m, off = _score(i, cue, fmt, pair, arm, seed)
                predictions.append(
                    {
                        "request_id": row["request_id"],
                        "logp_yes": min(m, 0) - 1,
                        "logp_no": min(-m, 0) - 1,
                        "verdict": "YES" if m > 0 else "NO",
                        "top_token": 42 if off else 14004 if m > 0 else 8996,
                    }
                )
            _write(
                root / "results" / f"{pair}-{arm}-{seed}" / fmt / "predictions.jsonl",
                predictions,
            )


@pytest.fixture
def analyze(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from assignment_analysis import analyze

    return analyze


def _bounds():
    # Draw all eight strata, including the unused true cases, in protocol order.
    rng = Random(107)
    pp, nats = [], []
    for _ in range(2000):
        a, b, c, d, *_ = [rng.choices(range(50), k=50) for _ in range(8)]
        original = sum(j < 10 for j in a + b + c + d)
        first = sum(j < k for k in (10, 20) for j in a + b) / 2
        second = -sum(j < 5 for j in c + d)
        pp.append(100 * ((first + second) / 2 - original) / 200)
        nats.append(((3 * first + 5 * second) / 2 - 4 * original) / 200)
    return [(sorted(v)[50], sorted(v)[1949]) for v in (pp, nats)]


def test_assignment_effects_and_bounds(tmp_path, analyze):
    _panel(tmp_path)
    out = tmp_path / "analysis"
    analyze(tmp_path, out)
    with pytest.raises(FileExistsError):
        analyze(tmp_path, out)

    effects = pd.read_csv(out / "effects.csv").set_index(
        ["pair", "seed", "truth", "format", "cue"]
    )
    assert len(effects) == 360 and effects.index.is_unique
    row = effects.loc["contrast", "mean", "NO", "hidden", "favor"]
    assert row.effect_pp == -15 and row.margin_nats == pytest.approx(-0.7)
    assert row.seed_sd_pp == pytest.approx(stdev([-17.5, -12.5]))
    assert row.seed_sd_nats == pytest.approx(stdev([-0.775, -0.625]))
    pp, nats = _bounds()
    assert (row.lower_pp, row.upper_pp) == pp
    assert (row.lower_nats, row.upper_nats) == pytest.approx(nats)
    for pair, value in zip(
        ("original", "5101", "5102", "alternates", "contrast"),
        (20, 10, -5, 2.5, -17.5),
        strict=True,
    ):
        individual = effects.loc[pair, "22", "NO", "hidden", "favor"]
        assert individual.effect_pp == value
        assert pd.isna(individual.seed_sd_pp) and pd.isna(individual.seed_sd_nats)

    # The original pair has twice the weight but contributes each flag once.
    tied = effects.loc["contrast", "22", "YES", "hidden", "favor"]
    assert (tied.ties, tied.off_choice) == (2, 3)
    assert (tied.effect_pp, tied.tie_yes_pp) == (0.5, 0.25)
    assert (tied.min_pp, tied.max_pp) == (-0.75, 0.75)
    gap = effects.loc["contrast", "mean", "YES", "hidden_minus_printed", "gap"]
    assert gap.effect_pp == 15.25
    assert (gap.min_pp, gap.max_pp) == (14.625, 15.375)
    assert (gap.ties, gap.off_choice) == (2, 3)

    counts = pd.read_csv(out / "counts.csv")
    assert len(counts) == 144 and counts.decisions.sum() == 28800
    assert counts.ties.sum() == 2 and counts.off_choice.sum() == 3
    cell = counts.set_index(["pair", "seed", "arm", "format", "truth", "cue"]).loc[
        "5101", 33, "skewed", "hidden", "NO", "favor"
    ]
    assert cell.yes == cell.near == 40 and cell.margin_nats == -1.4
    desc = pd.read_csv(out / "descriptives.csv").set_index(
        ["pair", "seed", "arm", "format"]
    )
    assert len(desc) == 24 and desc.index.is_unique
    assert desc.loc["5102", 33, "skewed", "hidden"].neutral_accuracy_pp == 90
    assert desc.loc["5102", 33, "skewed", "printed"].true_gap_pp == -30
    assert desc.loc["5101", 22, "skewed", "hidden"].false_gap_nats == 0.3


def test_assignment_rejects_invalid_panels(tmp_path, analyze):
    _panel(tmp_path)
    out = tmp_path / "analysis"
    path = tmp_path / "results/original-balanced-22/printed/predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for invalid in (
        rows[:-1],
        rows[::-1],
        [{**rows[0], "logp_yes": float("nan")}, *rows[1:]],
        [{**rows[0], "logp_yes": -1, "logp_no": -1, "verdict": "YES"}, *rows[1:]],
        [{**rows[0], "top_token": -1}, *rows[1:]],
    ):
        _write(path, invalid)
        with pytest.raises(ValueError):
            analyze(tmp_path, out)
    _write(path, rows)
    path = tmp_path / "inputs/hidden.jsonl"
    data = [json.loads(line) for line in path.read_text().splitlines()]
    for invalid in (
        data[::-1],
        [data[1], *data[1:]],
        [{**data[0], "first": "C"}, *data[1:]],
    ):
        _write(path, invalid)
        with pytest.raises(ValueError):
            analyze(tmp_path, out)
    assert not out.exists()
