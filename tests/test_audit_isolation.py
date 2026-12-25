"""Replay the isolation design with synthetic replies, without inference."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def panel(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import audit_isolation
    import isolation_inputs

    rows = isolation_inputs.requests(json.loads(audit_isolation.CASES.read_text()))
    path = tmp_path / "requests.jsonl"
    _write(path, reversed(rows))
    return audit_isolation, path, {r["request_id"]: r for r in rows}


def _direct(yes):
    # Exercise the strict boundary with a tie on every NO.
    return {
        "verdict": "YES" if yes else "NO",
        "logp_yes": -1,
        "logp_no": -2 if yes else -1,
    }


def _predictions(rows):
    result = {}
    for rid, q in rows.items():
        if q["arm"] == "implied":
            answer = {"text": "  " + "% | ".join(q["gold"]) + "%\n"}
        else:
            answer = _direct(q["truth"])
        result[rid] = {"request_id": rid, **answer}
    return result


def _cli(*paths):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-S", SCRIPTS / "audit_isolation.py", *paths]
        )
    )


def test_standalone_replay_and_reuse(panel, tmp_path):
    _, path, rows = panel
    assert _cli(path) == {"papers": 29, "requests": 1566, "models": {}}
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    replies = _predictions(rows)
    _write(a, replies.values())
    replies["007-main-false-early-full"].update(_direct(True))
    replies["032-mirror-false-late-focus"].update(_direct(True))
    replies["007-mirror-lose-single-focus"].update(_direct(True))
    replies["007-main-false-single-only"].update(_direct(True))
    replies["032-main-edit-single-only"].update(_direct(False))
    replies["007-main-false-early-implied"]["text"] = "4|2"  # reversed
    replies["007-main-edit-late-implied"]["text"] = "1 | 2 (checked)"
    replies["007-main-win-single-implied"]["text"] = "-.5| -0.50%"
    replies["007-main-lose-single-implied"]["text"] = "+.5% | 4"  # still NO
    replies["007-main-reverse-late-implied"]["text"] = "2.0 | +4.00"
    replies["032-main-reverse-early-implied"]["text"] = ""
    _write(b, reversed(replies.values()))
    models = _cli(path, a, b)["models"]
    correct = {
        "early_false_yes": 0,
        "late_false_yes": 0,
        "decisive_correct": 58,
        "agreement_correct": 58,
        "invalid": 0,
    }
    perfect = {arm: correct for arm in ("full", "focus", "only")}
    perfect["implied"] = correct | {"exact": 232}
    assert models["a"] == {"main": perfect, "mirror": perfect}
    assert models["b"]["mirror"] == perfect | {
        "focus": correct
        | {"late_false_yes": 1, "decisive_correct": 57, "agreement_correct": 57}
    }
    assert models["b"]["main"] == {
        "full": correct | {"early_false_yes": 1, "decisive_correct": 57},
        "focus": correct,
        "only": correct
        | {
            "early_false_yes": 1,
            "late_false_yes": 1,
            "decisive_correct": 54,
            "agreement_correct": 56,
        },
        "implied": correct
        | {
            "early_false_yes": 1,
            "decisive_correct": 56,
            "agreement_correct": 57,
            "invalid": 3,
            "exact": 227,
        },
    }


def test_corrupt_requests(panel):
    audit, path, rows = panel
    q = rows["007-main-false-early-full"]
    focus = rows["007-main-false-early-focus"]
    copy = rows["007-main-false-early-implied"]
    only = rows["007-main-false-single-only"]
    for broken in (
        q | {"claim_row": 1 - q["claim_row"]},
        q | {"truth": 0},
        q | {"mode": "mirror"},
        q | {"prompt": q["prompt"].replace("| 1 |", "| 1.0 |", 1)},
        q | {"prompt": rows["007-main-false-late-full"]["prompt"]},
        q | {"prompt": rows["007-main-edit-early-full"]["prompt"]},
        focus
        | {
            "prompt": focus["prompt"].replace(
                "Use only the Instruction Following", "Use only the Coding"
            )
        },
        copy
        | {"prompt": copy["prompt"].replace("on Instruction Following.", "on Coding.")},
        copy | {"prompt": copy["prompt"].replace("row order", "order")},
        only | {"prompt": q["prompt"]},
        only | {"prompt": only["prompt"].replace("| 4", "| 5"), "gold": ["2", "5"]},
        only | {"order": "early"},
    ):
        _write(path, [broken])
        with pytest.raises(ValueError, match="Invalid request"):
            audit.requests(path)
    _write(path, [q])
    with pytest.raises(ValueError, match="Incomplete"):
        audit.requests(path)
    _write(path, [q, q])
    with pytest.raises(ValueError, match="Duplicate"):
        audit.requests(path)


def test_corrupt_replies(panel, tmp_path):
    audit, path, rows = panel
    replies = _predictions(rows)
    out = tmp_path / "bad.jsonl"
    direct = replies.pop("007-main-false-early-full")
    _write(out, replies.values())
    with pytest.raises(ValueError, match="Incomplete"):
        audit.audit(path, [out])
    for change, error in (
        ({"verdict": "YES"}, "Verdict"),
        ({"logp_no": -float("inf")}, "probability"),
        ({"logp_yes": 0.1}, "probability"),
        ({"logp_yes": False}, "probability"),
    ):
        _write(out, [direct | change, *replies.values()])
        with pytest.raises(ValueError, match=error):
            audit.audit(path, [out])
    _write(out, [direct, direct, *replies.values()])
    with pytest.raises(ValueError, match="Duplicate"):
        audit.audit(path, [out])
    replies["007-main-win-single-implied"]["text"] = None
    _write(out, [direct, *replies.values()])
    with pytest.raises(TypeError, match="reply text"):
        audit.audit(path, [out])
