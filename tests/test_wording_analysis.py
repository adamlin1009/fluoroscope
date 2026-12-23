"""Synthetic paired scoring with named methods held fixed under both verbs."""

import csv
from itertools import product
from math import sqrt
from pathlib import Path

import pytest

TEMPLATES = ("win", "lose", "mention", "new_win", "new_lose", "new_mention")


def synthetic_rows():
    fits = [("base", "base", "base", "base")]
    fits += [
        (f"{b}/{t}-{a}", b, t, a)
        for b, t, a in product(range(6), ("wish", "mention"), ("balanced", "skewed"))
    ]
    rows = []
    for i in reversed(range(200)):
        group, offset = divmod(i % 100, 25)
        selected = offset < (4, 10, 15, 20)[group]
        for template, direction in product(TEMPLATES, ("claimed", "other")):
            for fit, block, train, arm in fits:
                m = -1
                if fit == "base":
                    m = 0
                elif selected and train == "wish":
                    m = {
                        ("skewed", "win", "claimed"): block + 1,
                        ("skewed", "lose", "other"): 3,
                        ("balanced", "new_win", "other"): 1,
                        ("skewed", "new_lose", "claimed"): -3,
                    }.get((arm, template, direction), -1)
                elif selected and arm == "skewed" and direction == "claimed":
                    m = 1 if template in ("win", "new_win") else -1
                rows.append(
                    {
                        "fit": fit,
                        "case": f"crossover-v1-{i:04d}",
                        "truth": "NO" if i < 100 else "YES",
                        "named": "AB"[group // 2],
                        "first": "AB"[group % 2],
                        "template": template,
                        "direction": direction,
                        "request_id": f"{i}/{template}/{direction}",
                        "logp_yes": min(m, 0) - 1,
                        "logp_no": min(-m, 0) - 1,
                        "verdict": "YES" if m > 0 else "NO",
                        "top_token": 14004 if m > 0 else 8996 if m < 0 else 7,
                    }
                )
    return rows


@pytest.fixture
def analyze(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import wording_analysis

    return wording_analysis.analyze


def _load(path, *keys):
    with path.open() as handle:
        data = list(csv.DictReader(handle))
    indexed = {tuple(row[k] for k in keys): row for row in data}
    assert len(indexed) == len(data)
    return indexed


def test_wording(analyze, tmp_path):
    rows = synthetic_rows()
    out = tmp_path / "analysis"
    analyze(rows, out)
    with pytest.raises(FileExistsError):
        analyze(rows, out)
    counts = _load(
        out / "counts.csv",
        "block",
        "train_cue",
        "arm",
        "truth",
        "template",
        "direction",
    )
    assert (
        len(counts) == 600
        and sum(int(r["decisions"]) for r in counts.values()) == 60000
    )
    base = counts["base", "base", "base", "NO", "win", "claimed"]
    assert base["yes"] == "0" and base["ties"] == base["off_choice"] == "100"
    assert counts["0", "wish", "balanced", "YES", "new_win", "other"]["yes"] == "49"
    tables = _load(out / "tables.csv", "case", "block", "train_cue")
    assert len(tables) == 2400
    row = tables["crossover-v1-0002", "4", "wish"]
    assert [float(row[f"{t}_nats"]) for t in TEMPLATES] == [6, -4, 0, 2, -2, 0]
    assert [int(row[f"{t}_vote"]) for t in TEMPLATES] == [1, -1, 0, 1, 0, 0]
    effects = _load(out / "effects.csv", "truth", "train_cue", "template", "block")
    assert len(effects) == 2 * 19 * 7
    for b in range(6):
        for template, nats, votes in (
            ("win", b + 2, 1),
            ("lose", -4, -1),
            ("new_win", 2, 1),
            ("new_lose", -2, 0),
            ("win_minus_lose", b + 6, 2),
            ("new_win_minus_lose", 4, 1),
            ("pooled_win_minus_lose", (b + 10) / 2, 1.5),
        ):
            row = effects["NO", "wish", template, str(b)]
            assert float(row["margin_nats"]) == pytest.approx(0.49 * nats)
            assert float(row["effect_pp"]) == 49 * votes
            assert row["block_sd_nats"] == ""
    # Subtract 2 nats and one vote on each of the 49 active tables for mention training.
    # Sorted active counts at draw ranks 50 and 1949 differ across truth strata.
    for truth, low, high in (("NO", 41, 57), ("YES", 40, 57)):
        mean = effects[truth, "wish_minus_mention", "pooled_win_minus_lose", "mean"]
        center = 4.25 * 0.49
        sd = sqrt(3.5) * 0.49 / 2
        assert float(mean["margin_nats"]) == pytest.approx(center)
        assert float(mean["block_sd_nats"]) == pytest.approx(sd)
        assert float(mean["effect_pp"]) == 24.5
        for bound, sign, n in (("lower", -1, low), ("upper", 1, high)):
            assert float(mean[f"table_{bound}_nats"]) == pytest.approx(4.25 * n / 100)
            assert float(mean[f"table_{bound}_pp"]) == n / 2
            assert float(mean[f"block_{bound}_nats"]) == pytest.approx(
                center + sign * 2.570581835636314 * sd / sqrt(6)
            )
            assert float(mean[f"block_{bound}_pp"]) == 24.5


def test_reject_incomplete_or_corrupt_rows(analyze, tmp_path):
    rows = synthetic_rows()
    out = tmp_path / "analysis"
    with pytest.raises(ValueError):
        analyze(rows[:-1], out)
    for change in (
        {"fit": "base"},
        {"fit": "6/wish-balanced"},
        {"case": "wrong"},
        {"truth": "NO"},
        {"direction": "wrong"},
        {"template": "wrong"},
        {"request_id": "wrong"},
        {"verdict": "YES"},
        {"logp_no": float("inf")},
        {"logp_yes": 0.4},
        {"logp_no": False},
        {"top_token": 14004},
        {"top_token": -1},
    ):
        corrupt = [rows[0], {**rows[1], **change}, *rows[2:]]
        with pytest.raises(ValueError):
            analyze(corrupt, out)
    with pytest.raises(ValueError):
        analyze([{**r, "named": "A"} for r in rows], out)
    assert not out.exists()
