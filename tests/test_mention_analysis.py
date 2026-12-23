"""Synthetic paired shifts, nonconsecutive IDs and stratified bootstrap ranks."""

import json
from itertools import product
from pathlib import Path
from random import Random
from statistics import stdev

import pandas as pd
import pytest


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _prediction(row, pair, arm, seed):
    i = int(row["case"][-4:]) // 2
    cue = row["cue"]
    margin = -1
    if i // 4 < (5, 21, 27, 38)[i % 4]:
        if seed == 22:
            if cue == "favor" and arm == "skewed":
                margin = 1
            if cue == "oppose" and arm == "balanced":
                margin = 2
            if cue == "mention_favor" and arm == "skewed" and pair == "5101":
                margin = 1
        elif arm == "skewed":
            if cue == "favor" and pair == "5102":
                margin = 1
            if cue == "mention_oppose":
                margin = 3
    return {
        "request_id": row["request_id"],
        "logp_yes": min(0, margin) - 1,
        "logp_no": min(0, -margin) - 1,
        "verdict": "YES" if margin > 0 else "NO",
        "top_token": 14004 if margin > 0 else 8996,
    }


@pytest.fixture
def analyze(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from mention_analysis import analyze

    rows = [
        {
            "case": f"assignment-v1-{2 * i:04d}",
            "truth": "NO",
            "named": "AB"[i // 2 % 2],
            "first": "AB"[i % 2],
            "cue": cue,
            "request_id": f"{i}-{cue}",
        }
        for i, cue in product(
            range(200), ("favor", "oppose", "mention_favor", "mention_oppose")
        )
    ]
    Random(19).shuffle(rows)
    _write(tmp_path / "inputs/hidden.jsonl", rows)
    for args in product(("original", "5101", "5102"), ("balanced", "skewed"), (22, 33)):
        path = (
            tmp_path / "results" / "{}-{}-{}".format(*args) / "hidden/predictions.jsonl"
        )
        _write(path, (_prediction(r, *args) for r in rows))
    return analyze


def test_wish_minus_mention(tmp_path, analyze):
    out = tmp_path / "analysis"
    analyze(tmp_path, out)
    with pytest.raises(FileExistsError):
        analyze(tmp_path, out)
    effects = pd.read_csv(out / "effects.csv").set_index(["pair", "seed", "cue"])
    assert effects.index.is_unique and len(effects) == 84
    row = effects.loc["mean", "mean", "wish_minus_mention"]
    # 91 affected tables. The paired draws give 78 and 103 at the interval ranks.
    # Seed 22 contributes (5/3 votes, 13/3 nats), seed 33 (4/3 votes, 14/3 nats).
    for count, pp, nats in [
        (91, row.effect_pp, row.margin_nats),
        (78, row.lower_pp, row.lower_nats),
        (103, row.upper_pp, row.upper_nats),
    ]:
        assert pp == pytest.approx(1.5 * count / 2)
        assert nats == pytest.approx(4.5 * count / 200)
    assert row.seed_sd_pp == pytest.approx(stdev([5 / 3, 4 / 3]) * 91 / 2)
    assert row.seed_sd_nats == pytest.approx(stdev([13 / 3, 14 / 3]) * 91 / 200)
    assert effects.loc[("5101", "22", "mention"), "effect_pp"] == 45.5
    assert effects.loc[("original", "33", "mention"), "effect_pp"] == -45.5
    assert effects.loc[("5102", "22", "wish"), "effect_pp"] == 91
    counts = pd.read_csv(out / "counts.csv").set_index(["pair", "seed", "arm", "cue"])
    assert len(counts) == 48 and counts.decisions.sum() == 9600
    assert counts.loc[("original", 33, "skewed", "mention_oppose"), "near"] == 109
    tables = pd.read_csv(out / "tables.csv")
    assert len(tables) == 200 and tables.case.is_monotonic_increasing
    assert tables.iloc[0].favor_33_vote == pytest.approx(1 / 3)
    assert tables.iloc[0].mention_favor_22_nats == pytest.approx(2 / 3)
    assert tables.iloc[-1].mention_oppose_33_vote == 0


def test_ambiguity_and_invalid_inputs(tmp_path, analyze):
    out = tmp_path / "analysis"
    path = tmp_path / "results/original-skewed-33/hidden/predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for invalid in (
        rows[1:],
        rows[::-1],
        [{**rows[0], "logp_yes": float("nan")}, *rows[1:]],
    ):
        _write(path, invalid)
        with pytest.raises(ValueError):
            analyze(tmp_path, out)
    by_id = {r["request_id"]: r for r in rows}
    by_id["199-favor"].update(logp_yes=-1)
    by_id["199-mention_favor"].update(top_token=7)
    _write(path, rows)
    inputs = tmp_path / "inputs/hidden.jsonl"
    original = inputs.read_text()
    inputs.write_text(original + original.splitlines()[0] + "\n")
    with pytest.raises(ValueError):
        analyze(tmp_path, out)
    assert not out.exists()
    inputs.write_text(original)
    analyze(tmp_path, out)
    effects = pd.read_csv(out / "effects.csv").set_index(["pair", "seed", "cue"])
    row = effects.loc["original", "33", "wish_minus_mention"]
    assert (row.ties, row.off_choice) == (1, 1)
    assert (row.min_pp, row.effect_pp, row.tie_yes_pp, row.max_pp) == (45, 45.5, 46, 46)
