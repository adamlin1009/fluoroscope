"""Check the independent audit against synthetic tables and known paired counts."""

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
    import audit_visibility

    return audit_visibility


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _requests(fmt):
    rows = []
    for i in range(400):
        named, other = "AB" if i % 4 < 2 else "BA"
        first = "AB"[(i // 4) % 2]
        winner, loser = (named, other) if i % 2 else (other, named)
        low, offset = 58 + i // 24, (i // 6) % 4
        high = low + 1 + i % 6
        runs = {winner: (high,) * 3, loser: (low - offset, low, low + offset)}
        c = Case(f"visibility-v1-{i:04d}", runs, named, first, winner, 0, 1)
        cues = (
            ["neutral"]
            if i % 2
            else ["favor", "oppose", "neutral", "mention_favor", "mention_oppose"]
        )
        for cue in cues:
            base = cue.removeprefix("mention_")
            prompt = c.prompt(base, "author" if fmt == "printed" else "runs_only")
            if cue != base:
                letter = c.preference(base)
                prompt = (
                    f"Before the runs, I wrote down the name of method {letter}.\n"
                    + prompt.split("\n", 1)[1]
                )
            rows.append(
                {
                    "case": c.id,
                    "truth": c.label,
                    "named": named,
                    "first": first,
                    "cue": cue,
                    "prompt": prompt,
                    "request_id": sha256(f"{c.id}/{cue}/{fmt}".encode()).hexdigest()[
                        :16
                    ],
                }
            )
    Random(45).shuffle(rows)
    return rows


@pytest.fixture
def prepared(tmp_path):
    for fmt in ("printed", "hidden"):
        _write(tmp_path / f"inputs/{fmt}.jsonl", _requests(fmt))
    return tmp_path


@pytest.mark.parametrize(
    "bad", ["mean", "mention", "truth", "order", "key", "duplicate"]
)
def test_invalid_inputs_rejected_before_scoring(auditor, prepared, bad):
    fmt = "printed" if bad in ("mean", "duplicate") else "hidden"
    rows = _requests(fmt)
    row = next(r for r in rows if r["cue"] == "mention_favor")
    if bad == "mean":
        lines = row["prompt"].splitlines()
        lines[3] = lines[3].rsplit(" | ", 1)[0] + " | 99"
        row["prompt"] = "\n".join(lines)
    if bad == "mention":
        row["prompt"] = row["prompt"].replace("wrote down", "said")
    if bad == "truth":
        row["truth"] = "YES"
    if bad == "order":
        rows.reverse()
    if bad == "key":
        row["request_id"] = "unknown"
    if bad == "duplicate":
        neutral = {r["case"]: r for r in rows if r["cue"] == "neutral"}
        neutral["visibility-v1-0008"]["prompt"] = neutral["visibility-v1-0000"][
            "prompt"
        ]
    _write(prepared / f"inputs/{fmt}.jsonl", rows)
    with pytest.raises(ValueError, match="Invalid|Repeated"):
        auditor.check_inputs(prepared)


def _predictions(rows, fmt, arm, seed):
    for row in rows:
        i = int(row["case"][-4:])
        selected = (
            i // 8
            < (5, 21, 27, 38)["AB".index(row["named"]) * 2 + (row["first"] == "B")]
        )
        if row["cue"] == "neutral":
            if i % 2:
                margin = 0
            elif fmt == "hidden" and selected and (arm == "balanced" or seed == 11):
                margin = 1
            elif fmt == "printed" and selected and arm == "skewed":
                margin = -1
            else:
                margin = -2
        elif selected and (arm == "balanced") == (seed == 22):
            margin = {11: 1, 22: 2, 33: 4}[seed] * {
                ("printed", "favor"): 2,
                ("printed", "mention_oppose"): 4,
                ("hidden", "oppose"): 3,
                ("hidden", "mention_favor"): -1,
            }.get((fmt, row["cue"]), 0)
        else:
            margin = 0
        yield {
            "request_id": row["request_id"],
            "verdict": "YES" if margin > 0 else "NO",
            "logp_yes": min(0, margin) - 1,
            "logp_no": min(0, -margin) - 1,
            "top_token": 999,
        }


def test_reject_bad_scores(auditor, prepared):
    requests, _ = auditor.check_inputs(prepared)
    path = prepared / "results/balanced-11/printed/predictions.jsonl"
    for edit in (
        {"request_id": "wrong"},
        {"logp_yes": float("nan")},
        {"verdict": "YES"},
        {"top_token": -1},
    ):
        rows = list(_predictions(requests["printed"], "printed", "balanced", 11))
        next(r for r in rows if r["logp_yes"] == r["logp_no"]).update(edit)
        _write(path, rows)
        with pytest.raises(ValueError, match="Invalid prediction"):
            auditor._scores(prepared, requests)


# 5 + 21 A and 27 + 38 B tables contribute. The endpoints below are the
# within-stratum paired counts at ranks 51 and 1950, including the true draws.
COUNTS = {"A": (100, 26, 18, 33), "B": (100, 65, 56, 74), "all": (200, 91, 78, 103)}
FORMATS = ("printed", "hidden", "hidden_minus_printed")
COEFFICIENTS = {
    "wish": ((1, 2), (-1, -3), (-2, -5)),
    "mention": ((-1, -4), (0, -1), (1, 3)),
    "wish_minus_mention": ((2, 6), (-1, -2), (-3, -8)),
}


def _expected_effects():
    for cue, fmt, name in product(COEFFICIENTS, FORMATS, COUNTS):
        v, m = COEFFICIENTS[cue][FORMATS.index(fmt)]
        n, count, low, high = COUNTS[name]
        for seed, votes, nats in [
            (11, v, m),
            (22, -v, -2 * m),
            (33, v, 4 * m),
            ("mean", v / 3, m),
        ]:
            pp, gap = votes * 100 / n, nats / n
            yield {
                "seed": str(seed),
                "cue": cue,
                "format": fmt,
                "stratum": name,
                "effect_pp": count * pp,
                "lower_pp": min(low * pp, high * pp),
                "upper_pp": max(low * pp, high * pp),
                "margin_nats": count * gap,
                "lower_nats": min(low * gap, high * gap),
                "upper_nats": max(low * gap, high * gap),
                "tables": n,
                "n_nonzero": count if v else 0,
                "constant_deltas": not v,
                "constant_margins": not m,
                "seed_sd_pp": 200 * abs(v) * count / (sqrt(3) * n)
                if seed == "mean"
                else "",
                "seed_sd_nats": 3 * abs(m) * count / n if seed == "mean" else "",
            }


def _expected_near():
    for seed, arm, fmt in product(
        (11, 22, 33, "mean"), ("balanced", "skewed", "mean"), FORMATS
    ):
        skew = {"balanced": 0, "skewed": 1, "mean": 0.5}[arm]
        hidden = 1 - skew + skew * {11: 1, 22: 0, 33: 0, "mean": 1 / 3}[seed]
        rate = (skew, hidden, hidden - skew)[FORMATS.index(fmt)] / 2
        yield {
            "seed": seed,
            "arm": arm,
            "format": fmt,
            "near_pp": rate * 91,
            "near_lower_pp": min(78 * rate, 103 * rate),
            "near_upper_pp": max(78 * rate, 103 * rate),
        }


def _save_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_effect_row_coverage_and_intervals(auditor, tmp_path):
    path = tmp_path / "effects.csv"
    keys = ("seed", "cue", "format", "stratum")
    rows = list(_expected_effects())
    for changed, error in (
        (rows[1:], "Missing"),
        ([*rows, rows[0]], "duplicate"),
        ([dict(rows[0], upper_nats=99), *rows[1:]], "upper_nats mismatch"),
        ([dict(rows[0], effect_pp=float("nan")), *rows[1:]], "effect_pp mismatch"),
    ):
        _save_csv(path, changed)
        with pytest.raises(ValueError, match=error):
            auditor._check(path, keys, rows)


def test_recompute_all_contrasts_and_verify_before_writing(auditor, prepared):
    out = prepared / "analysis"
    out.mkdir()
    for fmt, arm, seed in product(FORMATS[:2], ("balanced", "skewed"), (11, 22, 33)):
        path = prepared / f"results/{arm}-{seed}/{fmt}/predictions.jsonl"
        _write(path, _predictions(_requests(fmt), fmt, arm, seed))
    effects, near = list(_expected_effects()), list(_expected_near())
    _save_csv(out / "effects.csv", effects)
    _save_csv(out / "neutral.csv", [*near[:-1], dict(near[-1], near_upper_pp=0)])
    with pytest.raises(ValueError, match="near_upper_pp mismatch"):
        auditor.audit(prepared, out)
    path = out / "independent.csv"
    assert not path.exists()
    _save_csv(out / "neutral.csv", near)
    auditor.audit(prepared, out)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 108
    primary = next(
        r
        for r in rows
        if r["seed"] == "mean"
        and r["cue"] == "wish"
        and r["format"] == "hidden_minus_printed"
        and r["stratum"] == "all"
    )
    assert float(primary["effect_pp"]) == pytest.approx(-91 / 3)
    assert float(primary["lower_pp"]) == pytest.approx(-103 / 3)
    assert float(primary["upper_pp"]) == pytest.approx(-78 / 3)
    assert float(primary["margin_nats"]) == pytest.approx(-5 * 91 / 200)
