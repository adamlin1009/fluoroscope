"""Synthetic paired tables with known stratified bootstrap ranks."""

from math import sqrt
from pathlib import Path

import pytest
from test_replay_neutral import _write

CUES = ("favor", "oppose", "mention_favor", "mention_oppose")
VOTES = {22: (3, -2, 1, -1), 33: (-1, 2, -3, 1)}


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import replay_mention

    return replay_mention.verify


def _tables():
    rows = []
    for i in range(200):
        group, offset = divmod(i, 50)
        hit = offset < (5, 21, 27, 38)[group]
        row = {
            "case": f"case-{i:04d}",
            "named": "AB"[group // 2],
            "first": "AB"[group % 2],
        }
        for seed, votes in VOTES.items():
            for cue, value in zip(CUES, votes, strict=True):
                row[f"{cue}_{seed}_vote"] = hit * value / 3
                row[f"{cue}_{seed}_nats"] = -hit * value
        rows.append(row)
    return rows[::-1]


def _effects():
    # 91 affected tables. Bootstrap counts at ranks 51 and 1950 are 78 and 103.
    changes = dict(zip(CUES, zip(*VOTES.values(), strict=True), strict=True))
    changes.update(wish=(5, -3), mention=(2, -4), wish_minus_mention=(3, 1))
    for cue, (a, b) in changes.items():
        sd = 91 * abs(a - b) / (200 * sqrt(2))
        for seed, value in ((22, a), (33, b), ("mean", (a + b) / 2)):
            low, high = sorted((78 * value, 103 * value))
            yield {
                "pair": "mean",
                "seed": seed,
                "cue": cue,
                "effect_pp": 91 * value / 6,
                "lower_pp": low / 6,
                "upper_pp": high / 6,
                "margin_nats": -91 * value / 200,
                "lower_nats": -high / 200,
                "upper_nats": -low / 200,
                "seed_sd_pp": 100 * sd / 3 if seed == "mean" else "",
                "seed_sd_nats": sd if seed == "mean" else "",
            }


def test_pooled_replay(replay, tmp_path):
    tables, effects = tmp_path / "tables", tmp_path / "effects"
    _write(tables, _tables())
    rows = list(_effects())
    _write(effects, rows)
    replay(tables, effects)
    rows[-1]["lower_nats"] -= 0.1
    _write(effects, rows)
    with pytest.raises(ValueError, match="wish_minus_mention lower_nats"):
        replay(tables, effects)


def test_reject_bad_panel(replay, tmp_path):
    tables, effects = tmp_path / "tables", tmp_path / "effects"
    data, rows = _tables(), list(_effects())
    _write(tables, data)
    for bad, error in (
        (rows[:-1], "Missing"),
        (rows + rows[:1], "repeated"),
        ([dict(rows[0], effect_pp="nan"), *rows[1:]], "effect_pp"),
    ):
        _write(effects, bad)
        with pytest.raises(ValueError, match=error):
            replay(tables, effects)
    _write(tables, [data[1], *data[1:]])
    with pytest.raises(ValueError, match="repeated table"):
        replay(tables, effects)
