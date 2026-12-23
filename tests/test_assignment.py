"""Rehearse 24 synthetic blocks with independent reconstruction and deadline checks."""

import time
from itertools import product
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

from fluoroscope.reviewer.model import Inputs


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import assignment as a

    monkeypatch.setattr(a.data, "ORIGINAL_SEED", 74814)
    monkeypatch.setattr(a.data, "DATA_SEED", 74815)
    monkeypatch.setattr(a, "DATA_SEED", 74816)
    return a


def test_draw_and_pairing(study, monkeypatch):
    a = study
    rows = a.requests()
    assert rows == a.requests()
    used = a.data._original_signatures()
    used.update(a.data._signature(c.rows.values()) for c in a.data._cases(used.copy()))
    monkeypatch.setattr(a.data, "DATA_SEED", a.DATA_SEED)
    expected = a.data._cases(used)
    assert len({r["request_id"] for block in rows.values() for r in block}) == 2400
    for fmt, block in rows.items():
        for row in block:
            case = expected[int(row["case"][-4:])]
            assert row["prompt"] == case.prompt(row["cue"], a.data.FORMATS[fmt])
            assert a.data._signature(case.rows.values()) not in used


def test_deadline(study):
    with pytest.raises(ValueError), study.cutoff("2026-01-01T00:00:00"):
        pytest.fail("Missing timezone accepted")
    with pytest.raises(TimeoutError), study.cutoff("2000-01-01T00:00:00Z"):
        pytest.fail("Expired budget accepted")


def test_freeze_resume_and_audit(study, tmp_path, monkeypatch):
    a, v = study, study.v
    root = tmp_path / "study"
    monkeypatch.setattr(a, "ARCHIVE", tmp_path / "out.tar")
    paths = {}
    for pair, arm, seed in product(
        ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33)
    ):
        key = f"{pair}-{arm}-{seed}"
        d = tmp_path / key
        d.mkdir()
        (d / "adapter_model.safetensors").write_text(key)
        (d / "adapter_config.json").write_text("{}")
        paths[key] = d
    contract = {"plan": {"device": "cpu", "batch_size": 8}, "files": {}}
    tok = SimpleNamespace(model_max_length=4096)
    monkeypatch.setattr(
        a,
        "parents",
        lambda: (
            contract,
            tok,
            paths,
            {k: v.adapter_file_hashes(d) for k, d in paths.items()},
        ),
    )
    monkeypatch.setattr(
        v,
        "encode",
        lambda t, rows: Inputs([[len(r["prompt"])] for r in rows], v.ANSWERS),
    )
    monkeypatch.setattr(v, "load_base", lambda _: None)
    monkeypatch.setattr(
        v, "PeftModel", SimpleNamespace(from_pretrained=lambda m, path: path.name)
    )
    for name in ("power_ready", "require_ac", "release"):
        monkeypatch.setattr(v, name, lambda: None)
    calls = []

    def score(model, ids, keys, batch):
        assert len(keys) == 1200 and batch == 8
        calls.append((model, keys[0]))
        if len(calls) == 3:
            raise InterruptedError
        rng = Random(str(calls[-1]))
        results = []
        for key in keys:
            margin = rng.randrange(-16, 17) / 8
            results.append(
                {
                    "request_id": key,
                    "verdict": "YES" if margin > 0 else "NO",
                    "logp_yes": min(margin, 0) - 1,
                    "logp_no": -max(margin, 0) - 1,
                    "top_token": 123
                    if rng.random() < 0.002
                    else 14004
                    if margin > 0
                    else 8996,
                }
            )
        return results, None

    monkeypatch.setattr(v, "score", score)
    a.prepare(root)
    pin = v.digest(root / "plan.json")
    with pytest.raises(TimeoutError):
        a.score_run(root, pin, time.time() + 600)
    assert not calls
    deadline = time.time() + 20000
    with pytest.raises(InterruptedError):
        a.score_run(root, pin, deadline)
    assert not (root / "analysis").exists()
    assert len(list((root / "results").glob("*/*/predictions.jsonl"))) == 2
    a.score_run(root, pin, deadline)
    assert len(calls) == 25 and len(set(calls)) == 24
    assert len((root / "analysis/independent.csv").read_text().splitlines()) == 361
    assert (
        v.digest(a.ARCHIVE)
        == a.ARCHIVE.with_suffix(".tar.sha256").read_text().split()[0]
    )
    a.score_run(root, pin, deadline)
    assert len(calls) == 25
    (root / "inputs/printed.jsonl").write_text("damaged")
    with pytest.raises(ValueError, match="Frozen file changed"):
        a.validate(root, pin)
