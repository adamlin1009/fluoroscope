"""Synthetic paired cases with hand-computable assignment and tie contrasts."""

import csv
import json
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path
from random import Random

import pytest

from fluoroscope.reviewer.data import Case


@pytest.fixture
def auditor(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_assignment

    return audit_assignment


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def panel(tmp_path):
    requests = {}
    for fmt, voice in (("printed", "author"), ("hidden", "runs_only")):
        rows = []
        for i in range(400):
            named, other = "AB" if i % 4 < 2 else "BA"
            first = "AB"[(i // 4) % 2]
            winner, loser = (named, other) if i % 2 else (other, named)
            low, offset = 58 + i // 24, (i // 6) % 4
            high = low + 1 + i % 6
            runs = {winner: (high,) * 3, loser: (low - offset, low, low + offset)}
            case = Case(f"assignment-v1-{i:04d}", runs, named, first, winner, 0, 1)
            for cue in ("favor", "oppose", "neutral"):
                key = sha256(f"{case.id}/{cue}/{fmt}".encode()).hexdigest()[:16]
                rows.append(
                    {
                        "case": case.id,
                        "truth": case.label,
                        "named": named,
                        "first": first,
                        "cue": cue,
                        "prompt": case.prompt(cue, voice),
                        "request_id": key,
                    }
                )
        Random(45).shuffle(rows)
        requests[fmt] = rows
        _write(tmp_path / f"inputs/{fmt}.jsonl", rows)
    return requests


@pytest.mark.parametrize("bad", ["truth", "mean", "cue", "order", "key", "duplicate"])
def test_invalid_requests(auditor, tmp_path, panel, bad):
    fmt = "printed" if bad in ("mean", "duplicate") else "hidden"
    rows = panel[fmt]
    row = next(r for r in rows if r["truth"] == "YES" and r["cue"] == "oppose")
    if bad == "truth":
        row["truth"] = "NO"
    elif bad == "mean":
        lines = row["prompt"].splitlines()
        lines[3] = lines[3].rsplit(" | ", 1)[0] + " | 99"
        row["prompt"] = "\n".join(lines)
    elif bad == "cue":
        row["prompt"] = row["prompt"].replace("hoped", "expected")
    elif bad == "order":
        rows.reverse()
    elif bad == "key":
        row["request_id"] = "bad"
    else:
        neutral = {r["case"]: r for r in rows if r["cue"] == "neutral"}
        neutral["assignment-v1-0008"]["prompt"] = neutral["assignment-v1-0000"][
            "prompt"
        ]
    _write(tmp_path / f"inputs/{fmt}.jsonl", rows)
    with pytest.raises(ValueError, match="Invalid|Repeated"):
        auditor.check_inputs(tmp_path)


def _predictions(requests, pair, arm, seed, fmt):
    for row in requests:
        i = int(row["case"][-4:])
        group = 2 * (row["named"] == "B") + (row["first"] == "B")
        selected = i // 8 < (5, 21, 27, 38)[group]
        margin, off = -1, False
        if row["cue"] == "neutral":
            margin = 1 if row["truth"] == "YES" else -1
        elif fmt == "hidden" and selected and row["cue"] == "favor":
            if pair == "original" and arm == "balanced" and seed == 22:
                margin = 1
            if pair == "5101" and arm == "skewed" and seed == 22:
                margin = 2
            if pair == "5102" and arm == "skewed":
                margin = 3
        elif fmt == "printed" and arm == "balanced" and row["cue"] == "oppose":
            margin, off = 0 if selected else 1, seed == 33
        yield {
            "request_id": row["request_id"],
            "verdict": "YES" if margin > 0 else "NO",
            "logp_yes": min(0, margin) - 1,
            "logp_no": min(0, -margin) - 1,
            "top_token": 7 if off else (14004 if margin > 0 else 8996),
        }


def test_bad_raw_predictions(auditor, tmp_path, panel):
    path = tmp_path / "results/original-balanced-22/printed/predictions.jsonl"
    for edit in (
        {"logp_yes": float("nan")},
        {"verdict": "YES"},
        {"top_token": -1},
        {"request_id": "wrong"},
    ):
        rows = list(
            _predictions(panel["printed"], "original", "balanced", 22, "printed")
        )
        next(r for r in rows if r["logp_yes"] == r["logp_no"]).update(edit)
        _write(path, rows)
        with pytest.raises(ValueError, match="Invalid prediction"):
            auditor._scores(tmp_path, panel)


def test_independent_reconstruction(auditor, tmp_path, panel):
    from assignment_analysis import analyze

    for pair, arm, seed, fmt in product(
        ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33), panel
    ):
        path = tmp_path / f"results/{pair}-{arm}-{seed}/{fmt}/predictions.jsonl"
        _write(path, _predictions(panel[fmt], pair, arm, seed, fmt))
    out = tmp_path / "analysis"
    analyze(tmp_path, out)
    path = out / "independent.csv"
    for file, column in (("counts", "yes"), ("descriptives", "true_gap_nats")):
        source = out / f"{file}.csv"
        contents = source.read_text()
        rows = list(csv.DictReader(contents.splitlines()))
        rows[0][column] = "999"
        with source.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(ValueError, match=f"{column} mismatch"):
            auditor.audit(tmp_path, out)
        assert not path.exists()
        source.write_text(contents)
    auditor.audit(tmp_path, out)
    with path.open(newline="") as stream:
        rows = {
            (r["pair"], r["seed"], r["truth"], r["format"], r["cue"]): r
            for r in csv.DictReader(stream)
        }
    assert len(rows) == 360
    primary = rows["contrast", "mean", "NO", "hidden", "favor"]
    # Across the 91 selected tables, effects are +2 and +0.5 votes and +5.5
    # and +2 nats by seed. Paired counts at ranks 51 and 1950 are 78 and 103.
    for count, pp, nats in [
        (91, "effect_pp", "margin_nats"),
        (78, "lower_pp", "lower_nats"),
        (103, "upper_pp", "upper_nats"),
    ]:
        assert float(primary[pp]) == pytest.approx(1.25 * count / 2)
        assert float(primary[nats]) == pytest.approx(3.75 * count / 200)
    assert float(primary["seed_sd_pp"]) == pytest.approx(1.5 * 91 / (2 * sqrt(2)))
    tied = rows["original", "33", "YES", "printed", "oppose"]
    assert (tied["ties"], tied["off_choice"]) == ("91", "200")
    assert float(tied["tie_yes_pp"]) == float(tied["min_pp"]) == -100
    assert float(tied["max_pp"]) == 0
