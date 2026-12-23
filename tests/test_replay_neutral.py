"""Synthetic public contrasts with known stratified bootstrap ranks."""

import csv
from pathlib import Path

import pytest


def _write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import replay_neutral

    return replay_neutral.verify


def _tables():
    rows = []
    for i in range(200):
        group, offset = divmod(i, 50)
        hit = offset < (5, 21, 27, 38)[group]
        row = {
            "case": f"example-{i:04d}",
            "named": "AB"[group // 2],
            "first": "AB"[group % 2],
        }
        for seed, factor in ((22, 1), (33, -0.5)):
            for cue, value in (("favor", 2), ("oppose", -1), ("neutral", 1)):
                row[f"{cue}_{seed}_vote"] = hit * factor * value
                row[f"{cue}_{seed}_nats"] = -3 * hit * factor * value
        rows.append(row)
    return rows[::-1]


def _estimates(cues):
    # 91 hits. Ranks 51 and 1950 are 78 and 103, or 79 and 102 if YES draws are skipped.
    for seed, factor in ((22, 1), (33, -0.5), ("mean", 0.25)):
        for cue, value in cues.items():
            x = factor * value / 200
            lo, hi = sorted((78 * x, 103 * x))
            yield {
                "pair": "contrast",
                "truth": "NO",
                "format": "hidden",
                "seed": seed,
                "cue": cue,
                "effect_pp": 9100 * x,
                "lower_pp": 100 * lo,
                "upper_pp": 100 * hi,
                "margin_nats": -273 * x,
                "lower_nats": -3 * hi,
                "upper_nats": -3 * lo,
            }


def test_replay_and_tampering(replay, tmp_path):
    paths = [tmp_path / f"{name}.csv" for name in ("tables", "assignment", "neutral")]
    _write(paths[0], _tables())
    _write(
        paths[1], list(_estimates({"favor": 2, "oppose": -1, "neutral": 1, "gap": 3}))
    )
    adjusted = list(_estimates({"favor_minus_neutral": 1, "oppose_minus_neutral": -2}))
    _write(paths[2], adjusted)
    replay(*paths)
    adjusted[-1]["lower_nats"] += 0.01
    _write(paths[2], adjusted)
    with pytest.raises(ValueError, match="lower_nats mismatch"):
        replay(*paths)


def test_reject_partial_or_duplicate_tables(replay, tmp_path):
    path = tmp_path / "tables.csv"
    rows = _tables()
    _write(path, rows[1:])
    with pytest.raises(ValueError, match="50 false tables"):
        replay(path, path, path)
    _write(path, [rows[1], *rows[1:]])
    with pytest.raises(ValueError, match="repeated table"):
        replay(path, path, path)
