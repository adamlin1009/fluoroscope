"""Synthetic transfer tests use invented evidence and deterministic signed changes."""

import csv
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path

import pytest

from fluoroscope.reviewer.data import OTHER, Case


def synthetic_rows():
    from transfer_lines import LINES

    fits = [("base", "base", "base")]
    fits.extend(product(range(6), ("wish", "mention"), ("balanced", "skewed")))
    rows = []
    for i in reversed(range(200)):
        truth = "NO" if i < 100 else "YES"
        group, offset = divmod(i % 100, 25)
        active = offset < (4, 10, 15, 20)[group]
        named, first = "AB"[group // 2], "AB"[group % 2]
        winner = named if truth == "YES" else OTHER[named]
        a, q = 50 + i % 20, i // 20
        values = {
            OTHER[winner]: (a, a, a + 1),
            winner: (a + q + 1, a + q + 1, a + q + 2),
        }
        case = Case(f"transfer-v1-{i:04d}", values, named, first, winner, 0, 1)
        body = case.prompt("favor", "runs_only").partition("\n")[2]
        for template, direction in product(LINES, ("claimed", "other")):
            letter = named if direction == "claimed" else OTHER[named]
            prompt = LINES[template].format(letter) + "\n" + body
            key = sha256(
                f"transfer/{case.id}/{template}/{direction}".encode()
            ).hexdigest()[:16]
            for b, train, arm in fits:
                fit = "base" if b == "base" else f"{b}/{train}-{arm}"
                m = 0 if fit == "base" else -1
                if active and fit != "base":
                    m = {
                        ("original_wish", "wish", "skewed", "claimed"): b + 1,
                        ("original_mention", "wish", "balanced", "claimed"): 1,
                        ("original_wish", "mention", "skewed", "other"): 2,
                        ("original_mention", "mention", "skewed", "other"): -3,
                        ("one_wish", "wish", "skewed", "claimed"): 1,
                        ("two_wish", "wish", "skewed", "claimed"): -3,
                        ("three_mention", "mention", "skewed", "other"): -4,
                    }.get((template, train, arm, direction), -1)
                rows.append(
                    {
                        "case": case.id,
                        "truth": truth,
                        "named": named,
                        "first": first,
                        "fit": fit,
                        "template": template,
                        "direction": direction,
                        "prompt": prompt,
                        "request_id": key,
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
    import transfer_analysis

    return transfer_analysis.analyze


def _index(path, *fields):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    index = {tuple(row[k] for k in fields): row for row in rows}
    assert len(index) == len(rows)
    return index


def test_transfer(analyze, tmp_path):
    rows = synthetic_rows()
    out = tmp_path / "analysis"
    analyze(rows, out)
    with pytest.raises(FileExistsError):
        analyze(rows, out)
    tables = _index(out / "tables.csv", "case", "pair", "block", "train", "evaluation")
    assert len(tables) == 19200
    row = tables["transfer-v1-0002", "original", "2", "mention", "wish"]
    assert float(row["other_nats"]) == 3 and int(row["other_vote"]) == 1
    assert float(row["claimed_nats"]) == 0 and int(row["claimed_vote"]) == 0
    idx = _index(out / "effects.csv", "truth", "pair", "train", "evaluation", "block")
    assert len(idx) == 882
    for b in range(6):
        for train, evaluation, mult in (
            ("wish", "wish", b + 2),
            ("wish", "mention", -2),
            ("mention", "wish", -3),
            ("mention", "mention", 2),
            ("wish", "difference", b + 4),
            ("mention", "difference", -5),
            ("difference", "wish", b + 5),
            ("difference", "mention", -4),
        ):
            row = idx["NO", "original", train, evaluation, str(b)]
            assert float(row["margin_nats"]) == pytest.approx(mult * 0.49)
            assert row["block_sd_nats"] == ""
        for pair, mult, votes in (
            ("original", b + 9, 3),
            ("one", 2, 1),
            ("two", -2, 0),
            ("three", 3, 0),
            ("novel", 1, 1 / 3),
            ("novel_minus_original", -b - 8, -8 / 3),
            ("novel_minus_half_original", -(b + 7) / 2, -7 / 6),
        ):
            row = idx["NO", pair, "difference", "difference", str(b)]
            assert float(row["margin_nats"]) == pytest.approx(mult * 0.49)
            assert float(row["effect_pp"]) == pytest.approx(votes * 49)
    # The pooled wish/wish margin change cancels, yet one pair changes votes.
    novel = idx["NO", "novel", "wish", "wish", "mean"]
    assert float(novel["margin_nats"]) == 0
    assert float(novel["effect_pp"]) == pytest.approx(49 / 3)
    for truth, lower in (("NO", 41), ("YES", 40)):
        row = idx[truth, "novel", "difference", "difference", "mean"]
        assert float(row["table_lower_pp"]) == pytest.approx(lower / 3)
        assert float(row["table_upper_pp"]) == pytest.approx(57 / 3)
        row = idx[truth, "novel_minus_original", "difference", "difference", "mean"]
        center = -10.5 * 0.49
        half = 2.570581835636314 * 0.49 * sqrt(3.5 / 6)
        assert float(row["margin_nats"]) == pytest.approx(center)
        assert float(row["block_lower_nats"]) == pytest.approx(center - half)
        assert float(row["block_upper_nats"]) == pytest.approx(center + half)
        assert float(row["table_lower_nats"]) == pytest.approx(-10.5 * 0.57)
        assert float(row["table_upper_nats"]) == pytest.approx(-10.5 * lower / 100)


def test_reject_invalid_panel(analyze, tmp_path):
    rows = synthetic_rows()
    out = tmp_path / "analysis"
    for edit in (
        {"fit": "base"},
        {"fit": "9/wish-skewed"},
        {"direction": "bad"},
        {"template": "bad"},
        {"truth": "NO"},
        {"request_id": "changed"},
        {"logp_yes": float("nan")},
        {"logp_no": 1},
        {"top_token": 14004},
        {"verdict": "YES"},
    ):
        with pytest.raises(ValueError):
            analyze([rows[0], {**rows[1], **edit}, *rows[2:]], out)
    with pytest.raises(ValueError):
        analyze(rows[1:], out)
    assert not out.exists()
