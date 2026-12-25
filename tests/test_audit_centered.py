"""Audit only generated inputs and synthetic answers. No inference or tokenizer."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
CASES = [
    {
        "paper": "a",
        "index": 7,
        "methods": ["A", "B"],
        "tasks": ["Alpha", "Beta", "Gamma"],
        "values": [["1", "4", "4"], ["2", "2", "2"]],
        "metric": "rank",
        "better": "lower",
    },
    {
        "paper": "b",
        "index": 8,
        "methods": ["X2", "X1"],
        "tasks": ["Green", "Blue", "Red"],
        "values": [["+3.5", "-.10", "4"], [".50", "1", "+.40"]],
        "metric": "increase (%)",
        "better": "higher",
    },
]


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def panel(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import audit_centered
    import centered_inputs

    source = tmp_path / "cases.json"
    requests = tmp_path / "requests.jsonl"
    source.write_text(json.dumps(CASES))
    rows = centered_inputs.requests(CASES)
    _write(requests, reversed(rows))
    return audit_centered, source, requests, rows


def _cli(*paths):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-S", SCRIPTS / "audit_centered.py", *paths]
        )
    )


def test_full_input_replay(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import centered_inputs

    source = ROOT / "docs/research/centered/cases.json"
    requests = tmp_path / "requests.jsonl"
    cases = json.loads(source.read_text())
    _write(requests, centered_inputs.requests(cases))
    assert _cli(source, requests) == {
        "papers": len(cases),
        "requests": 42 * len(cases),
        "models": {},
    }


def _outcomes(rows, hosted):
    result = {}
    for row in rows:
        if hosted and row["mode"] != "main":
            continue
        if not hosted and row["procedure"] == "repeat":
            continue
        rid = row["request_id"]
        # Deliberately wrong outside primary, tied scores on local NO.
        yes = row["truth"] != (row["mode"] != "main" or row["procedure"] == "repeat")
        if row["procedure"] == "copy":
            answer = {"text": "% | ".join(row["gold"]) + "%\n"}
        elif hosted:
            answer = {"text": " yes\n" if yes else "No"}
        else:
            answer = {
                "verdict": "YES" if yes else "NO",
                "logp_yes": -1,
                "logp_no": -2 if yes else -1,
            }
        result[rid] = {"request_id": rid, **answer}
    return result


def test_isolated_cli_and_pairing(panel, tmp_path):
    audit, source, requests, rows = panel
    local = tmp_path / "open.jsonl"
    hosted = tmp_path / "hosted.jsonl"
    _write(local, (r | {"model": "local"} for r in _outcomes(rows, False).values()))
    answers = _outcomes(rows, True)
    answers["007-main-false-early-direct"]["text"] = "YeS"
    answers["008-main-false-late-direct"]["text"] = "YES"
    answers["007-main-edit-early-direct"]["text"] = "NO"
    answers["008-main-edit-late-direct"]["text"] = "YES."
    answers["007-main-lose-single-direct"]["text"] = ""
    # A wrong original extraction changes both false-early and reverse-late.
    original = answers["007-main-false-early-copy"]
    original["text"] = "|".join(reversed(original["text"].strip().split("|")))
    answers["008-main-false-early-copy"]["text"] = "1 | 2 (verified)"
    answers["008-main-edit-early-copy"]["text"] = "-.7 | -0.70%"
    right_order = answers["008-main-win-single-copy"]
    right_order["text"] = right_order["text"].replace("+3.5", "+9")
    _write(hosted, reversed(answers.values()))
    models = _cli(source, requests, local, hosted)["models"]
    perfect = models["local"]
    assert perfect["extractions"] == {"n": 12, "exact": 12, "invalid": 0, "ties": 0}
    assert perfect["direct"] == perfect["copy"]
    assert perfect["copy"]["edit_transitions"]["NO_YES"] == 4
    assert perfect["copy"]["reverse"]["early_yes"] == 2
    assert perfect["copy"]["agreement"]["accuracy"] == 1
    assert models["hosted"]["hosted"] and not perfect["hosted"]
    direct, copy = (models["hosted"][k] for k in ("direct", "copy"))
    assert direct["false"] == {
        "early_yes": 1,
        "late_yes": 1,
        "early_invalid": 0,
        "late_invalid": 0,
        "early_only": 1,
        "late_only": 1,
        "discordant": 2,
        "invalid_pairs": 0,
    }
    assert direct["edit"]["invalid_pairs"] == direct["edit"]["late_only"] == 1
    assert direct["edit"]["late_invalid"] == 1
    assert direct["edit"]["early_only"] == 0
    assert direct["edit_transitions"] == {
        "NO_YES": 2,
        "YES_NO": 1,
        "YES_YES": 0,
        "NO_NO": 0,
        "invalid": 1,
    }
    assert direct["agreement"] == {"n": 4, "correct": 3, "accuracy": 0.75}
    assert models["hosted"]["extractions"] == {
        "n": 12,
        "exact": 8,
        "invalid": 1,
        "ties": 1,
    }
    assert copy["n"] == 16 and copy["missing"] == 3
    assert copy["false"]["early_only"] == copy["reverse"]["early_only"] == 1
    assert copy["reverse"]["early_yes"] == 2 and copy["reverse"]["late_yes"] == 0
    assert copy["agreement"]["accuracy"] == 1
    _, mapping = audit.requests(source, requests)
    assert mapping["008-mirror-reverse-early-direct"] == "008-mirror-false-late-copy"


def test_corrupt_inputs(panel):
    audit, source, requests, rows = panel
    for subset, why in ((rows[:-1], "Incomplete"), (rows + rows[:1], "Duplicate")):
        _write(requests, subset)
        with pytest.raises(ValueError, match=why):
            audit.requests(source, requests)
    by_id = {r["request_id"]: r for r in rows}
    q = rows[0]
    lines = q["prompt"].splitlines()
    lines[2], lines[3] = lines[3], lines[2]
    key = by_id["007-key-false-early-direct"]
    for broken in [
        q | {"truth": 0},
        q | {"claim_row": 1 - q["claim_row"]},
        q | {"order": "late"},
        q | {"canonical": not q["canonical"]},
        q | {"prompt": "\n".join(lines)},
        q | {"prompt": q["prompt"].replace("| 4", "| 4.0", 1)},
        key | {"prompt": key["prompt"].replace("X = Alpha", "X = Gamma")},
        by_id["007-main-edit-early-direct"] | {"prompt": q["prompt"]},
        by_id["007-main-lose-single-copy"] | {"prompt": q["prompt"]},
        by_id["007-main-reverse-late-direct"] | {"prompt": q["prompt"]},
    ]:
        _write(requests, [broken])
        with pytest.raises(ValueError, match="Invalid request"):
            audit.requests(source, requests)
    for cases in (
        CASES[::-1],
        CASES * 2,
        [CASES[0] | {"values": [["1", "2", "3"]] * 2}],
    ):
        source.write_text(json.dumps(cases))
        with pytest.raises(ValueError, match="Duplicate|draw order|Tied"):
            audit.requests(source, requests)


def test_corrupt_outcomes(panel, tmp_path):
    audit, source, requests, rows = panel
    path = tmp_path / "test.jsonl"
    data = list(_outcomes(rows, False).values())
    for changed, why in (
        (data[:-1], "Incomplete"),
        (data + data[:1], "Duplicate"),
        ([data[0] | {"verdict": "YES"}, *data[1:]], "Verdict"),
        ([data[0] | {"logp_no": float("nan")}, *data[1:]], "probability"),
        ([data[0] | {"logp_no": 0.1}, *data[1:]], "probability"),
        ([data[0], data[1] | {"text": None}, *data[2:]], "Missing text"),
    ):
        _write(path, changed)
        with pytest.raises(ValueError, match=why):
            audit.audit(source, requests, [path])
    path.write_text('{"request_id":"one","request_id":"two"}\n')
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        audit.audit(source, requests, [path])
