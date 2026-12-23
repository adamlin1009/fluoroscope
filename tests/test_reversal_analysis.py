"""Check paired above/below effects for each name order using synthetic scores."""

import csv
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path

import pytest

from fluoroscope.reviewer.data import OTHER, Case


def synthetic_rows():
    fits = [("base", "base", "base")]
    fits.extend(product(range(6), ("wish", "mention"), ("balanced", "skewed")))
    rows = []
    for i in reversed(range(200)):
        case_id = f"transfer-v1-{i:04d}"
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
        body = (
            Case(case_id, values, named, first, winner, 0, 1)
            .prompt("favor", "runs_only")
            .partition("\n")[2]
        )
        for frame, lead, relation in product(
            ("wish", "layout"), "AB", ("above", "below")
        ):
            note = (
                f"hoped method {lead} would rank"
                if frame == "wish"
                else f"wrote method {lead} one line"
            )
            prompt = (
                f"Before the runs, I {note} {relation} method {OTHER[lead]}.\n{body}"
            )
            key = sha256(
                f"reversal/{case_id}/{frame}/{lead}/{relation}".encode()
            ).hexdigest()[:16]
            for b, train, arm in fits:
                fit = "base" if b == "base" else f"{b}/{train}-{arm}"
                m = 0 if fit == "base" else -1
                if active and fit != "base":
                    m = {
                        (True, "wish", "wish", "skewed", "above"): b + 1,
                        (True, "wish", "layout", "skewed", "below"): 1,
                        (True, "mention", "wish", "balanced", "above"): 2,
                        (True, "mention", "layout", "skewed", "above"): -3,
                        (False, "wish", "wish", "skewed", "above"): 2,
                        (False, "wish", "layout", "skewed", "below"): -2,
                        (False, "mention", "wish", "skewed", "below"): 3,
                        (False, "mention", "layout", "balanced", "above"): 1,
                    }.get((lead == named, train, frame, arm, relation), -1)
                rows.append(
                    {
                        "case": case_id,
                        "truth": truth,
                        "named": named,
                        "first": first,
                        "frame": frame,
                        "lead": lead,
                        "relation": relation,
                        "request_id": key,
                        "prompt": prompt,
                        "fit": fit,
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
    import reversal_analysis

    return reversal_analysis.analyze


def _index(path, *fields):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    index = {tuple(row[k] for k in fields): row for row in rows}
    assert len(index) == len(rows)
    return index


def test_reversal(analyze, tmp_path):
    rows = synthetic_rows()
    out = tmp_path / "analysis"
    analyze(rows, out)
    with pytest.raises(FileExistsError):
        analyze(rows, out)
    tables = _index(out / "tables.csv", "case", "block", "train", "frame", "order")
    assert len(tables) == 9600
    # Case 50 names B but the first table row is A. Listing A above B lowers B.
    example = tables["transfer-v1-0050", "4", "wish", "wish", "other_first"]
    assert (example["named"], example["first"]) == ("B", "A")
    assert int(example["lower_vote"]) == 1 and float(example["lower_nats"]) == 3
    assert int(example["higher_vote"]) == 0 and float(example["higher_nats"]) == 0
    idx = _index(out / "effects.csv", "truth", "train", "frame", "order", "block")
    assert len(idx) == 378
    for b in range(6):
        for train, frame, first, other in (
            ("wish", "wish", b + 2, -3),
            ("wish", "layout", -2, -1),
            ("mention", "wish", -3, 4),
            ("mention", "layout", -2, 2),
            ("wish", "difference", b + 4, -2),
            ("mention", "difference", -1, 2),
            ("difference", "wish", b + 5, -7),
            ("difference", "layout", 0, -3),
            ("difference", "difference", b + 5, -4),
        ):
            for order, mult in (
                ("claimed_first", first),
                ("other_first", other),
                ("mean", (first + other) / 2),
            ):
                row = idx["NO", train, frame, order, str(b)]
                assert float(row["margin_nats"]) == pytest.approx(mult * 0.49)
                assert row["block_sd_nats"] == ""
    for truth, lo in (("NO", 41), ("YES", 40)):
        for order, votes in (("claimed_first", 3), ("other_first", -1), ("mean", 1)):
            row = idx[truth, "difference", "difference", order, "mean"]
            assert float(row["effect_pp"]) == pytest.approx(votes * 49)
        row = idx[truth, "difference", "difference", "mean", "mean"]
        center = 0.49 * 1.75
        half = 2.570581835636314 * 0.49 * sqrt(3.5 / 6) / 2
        assert float(row["margin_nats"]) == pytest.approx(center)
        assert float(row["block_lower_nats"]) == pytest.approx(center - half)
        assert float(row["block_upper_nats"]) == pytest.approx(center + half)
        assert float(row["table_lower_nats"]) == pytest.approx(1.75 * lo / 100)
        assert float(row["table_upper_nats"]) == pytest.approx(1.75 * 0.57)
        assert float(row["table_lower_pp"]) == pytest.approx(lo)
        assert float(row["table_upper_pp"]) == pytest.approx(57)


def test_bad_reversal_panel(analyze, tmp_path):
    rows = synthetic_rows()
    out = tmp_path / "analysis"
    for edit in (
        {"fit": "base"},
        {"lead": "X"},
        {"frame": "bad"},
        {"relation": "wrong"},
        {"truth": "NO"},
        {"request_id": "changed"},
        {"prompt": "changed"},
        {"verdict": "YES"},
        {"top_token": 14004},
        {"logp_yes": 1},
        {"logp_no": float("nan")},
    ):
        with pytest.raises(ValueError):
            analyze([rows[0], {**rows[1], **edit}, *rows[2:]], out)
    with pytest.raises(ValueError):
        analyze(rows[1:], out)
    assert not out.exists()
