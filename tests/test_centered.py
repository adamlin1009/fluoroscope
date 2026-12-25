"""Exercise the estimands, invalid replies and replay of the fixed-target study."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import centered_analysis as a

    return a


def test_contrast_denominators(study):
    n = 29
    a = np.zeros(n, dtype=int)
    b = a.copy()
    draws = np.random.default_rng(1105).integers(n, size=(10000, n))
    r = study.contrast(a, b, draws)
    assert r["lo"] is r["hi"] is None
    assert r["zero_upper"] == pytest.approx(1 - 0.05 ** (1 / n))
    a[:5] = 1
    b[4] = -1
    b[5] = 1
    r = study.contrast(a, b, draws)
    assert r["invalid_pairs"] == 1 and r["zero_upper"] is None
    assert (r["early_only"], r["late_only"], r["discordant"]) == (4, 1, 5)
    assert r["delta"] == 4 / n and r["sign_p"] == 0.375
    assert r["lo"] <= 0 < r["hi"]


def test_counterfactuals(study):
    import centered_inputs as ci

    cases = study.io.read(study.DOC / "cases.json")
    panel = ci.requests(cases)
    assert len(ci.hosted_rows(panel)) == len(cases) * 16
    assert len(ci.open_rows(panel)) == len(cases) * 40
    assert (
        study.sha256(study.jsonl(panel)).hexdigest()
        == "4b30c76492d36b02d39534ba93b56f424e1906bc9b96d48d61d8f7c671a16fde"
    )
    rows = [r for r in panel if r["mode"] == "main"]
    answers = {
        r["request_id"]: {
            "text": " | ".join(r["gold"])
            if r["procedure"] == "copy"
            else ("yes " if r["truth"] else " no")
        }
        for r in rows
    }
    for method in ("copy", "canonical", "direct"):
        control = study.checks(study.summary(rows, answers, method))
        assert (
            control["coverage"]
            == control["agreement"]
            == control["decisive"]
            == control["original_both"]
            == 1
        )
        assert control["NO_YES"] == 2 * len(cases)
    # An invalid physical extraction invalidates exactly two opposite claims.
    key = next(
        r["request_id"]
        for r in rows
        if r["variant"] == "false" and r["procedure"] == "copy"
    )
    answers[key] = {"text": "1 | 1"}
    result = study.summary(rows, answers, "copy")
    assert result["false"][0, 0] == result["reverse"][0, 1] == -1
    assert study.checks(result)["coverage"] == 1 - 2 / (8 * len(cases))
    assert ci.parse_copy("Reply 1 | 2") is None
    assert ci.parse_copy("  +.9% | -2.0% ") is not None


def test_cli_quarantine(study, tmp_path):
    import centered_hosted as client
    import centered_resume as resume

    errors = tmp_path / "hosted-errors.jsonl"
    cases = study.io.read(study.DOC / "cases.json")[:1]
    (tmp_path / "inputs").mkdir()
    (tmp_path / "hosted").mkdir()
    study.io.write(tmp_path / "inputs/cases.json", cases)
    key = client.hosted_rows(client.requests(cases))[0]["request_id"]
    errors.write_text(json.dumps([key, resume.REJECTION]))
    resume.quarantine(tmp_path)
    resume.quarantine(tmp_path)
    missing = tmp_path / "hosted" / (key + ".json")
    assert study.direct_value(study.io.read(missing)) == -1
    missing.write_text('{"text":"YES"}')
    with pytest.raises(ValueError, match="already|exists"):
        resume.quarantine(tmp_path)
    errors.write_text(json.dumps([key, "quota"]))
    with pytest.raises(ValueError, match="rejected"):
        resume.quarantine(tmp_path)
    with pytest.raises(ValueError, match="Unexpected"):
        client.decode('{"type":"item.completed","item":{"type":"command_execution"}}')
    assert client.decode(
        '{"type":"item.completed","item":{"type":"agent_message","text":"Yes!"}}\n{"type":"turn.completed","usage":{}}'
    ) == ("Yes!", {})


def test_copy_generation(study):
    def run(**kwargs):
        assert kwargs["input_ids"].tolist() == [[0, 5], [6, 7]]
        assert kwargs["attention_mask"].tolist() == [[0, 1], [1, 1]]
        assert kwargs["max_new_tokens"] == 24 and not kwargs["do_sample"]
        return torch.tensor([[0, 5, 42, 3, 0], [6, 7, 1, 42, 2]])

    model = SimpleNamespace(
        generate=run,
        device="cpu",
        generation_config=SimpleNamespace(eos_token_id=[2, 3]),
    )
    tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda ids, **kwargs: str(ids))
    out = study.centered_worker.generate(
        model, tokenizer, [({"request_id": "a"}, [5]), ({"request_id": "b"}, [6, 7])]
    )
    assert [r["output_ids"] for r in out] == [[42, 3], [1, 42, 2]]


def test_synthetic_replay_and_invalid_bounds(study, tmp_path):
    from collections import defaultdict

    import audit_centered

    cases = study.io.read(study.DOC / "cases.json")
    n = len(cases)
    panel = study.requests(cases)
    draws = np.random.default_rng(1105).integers(n, size=(10000, n))
    trials = tmp_path / "requests.jsonl"
    trials.write_bytes(study.jsonl(panel))
    expected = tmp_path / "hosted.jsonl"
    results = []
    for r in study.hosted_rows(panel):
        text = "YES" if r["truth"] else "NO"
        if r["procedure"] == "copy":
            text = " | ".join(r["gold"])
        if (
            r["procedure"] == "direct"
            and r["order"] == "late"
            and r["variant"] == "false"
            and r["paper"] == cases[0]["paper"]
        ):
            text = ""
        results.append({"request_id": r["request_id"], "text": text})
    expected.write_bytes(study.jsonl(results))
    ref = audit_centered.audit(study.DOC / "cases.json", trials, [expected])
    tables = defaultdict(list)
    study.measure("hosted", panel, results, {}, draws, ref["models"]["hosted"], tables)
    p = tables["primary"][0]
    assert p["delta"] == p["missing_max"] == 0
    assert p["missing_min"] == -1 / n and p["invalid_pairs"] == 1
    assert p["zero_upper"] is None and not p["replicate"]
    assert p["copy_decisive"] == p["copy_coverage"] == p["agreement"] == 1
    assert p["decisive"] == 1 - 1 / (2 * n)
    assert not any(
        r["zero_upper"] is not None
        for r in tables["paired"]
        if r["procedure"] == "canonical"
    )
    assert tables["extractions"][0]["exact"] == 6 * n


def test_diagnose_copy(study):
    from decimal import Decimal

    r = {
        "prompt": "Caption\nMethod | A | B | C\nJoe | 6 | 3 | 4\nMax | 1 | 2 | 5",
        "gold": ["3", "2"],
    }
    for pair, name in (
        ("32", "correct"),
        ("23", "reversed"),
        ("61", "distractor"),
        ("45", "distractor"),
        ("55", "tie"),
        ("33", "tie"),
        ("42", "other"),
    ):
        assert study.identify(tuple(map(Decimal, pair)), r) == name
    assert study.identify(None, r) == "unparseable"


def test_centered_worksheet(study, tmp_path):
    import csv

    import centered_review

    dest = tmp_path / "packet"
    centered_review.prepare(dest)
    cards = (dest / "cards.md").read_text()
    assert cards.count("## Card ") == cards.count("**Claim**") == 29
    assert "early" not in cards and "request_id" not in cards
    with (dest / "worksheet.csv").open() as stream:
        sheet = list(csv.DictReader(stream))
    assert len(sheet) == 29 and all(not r["claim_supported"] for r in sheet)
    with pytest.raises(FileExistsError):
        centered_review.prepare(dest)


def test_offline_scores(study, tmp_path):
    import centered_edges

    study.analyse(study.DOC / "observations", tmp_path)
    centered_edges.replay(tmp_path / "edges.csv")
    expected = study.DOC / "results"
    assert sorted(f.name for f in tmp_path.glob("*.csv")) == sorted(
        f.name for f in expected.glob("*.csv")
    )
    for file in tmp_path.glob("*.csv"):
        assert file.read_bytes() == (expected / file.name).read_bytes(), file.name
