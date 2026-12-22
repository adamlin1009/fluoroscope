"""Rehearse the entire visibility runner without model access or research inputs."""

from itertools import product
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

from fluoroscope.reviewer.model import Inputs


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import visibility
    import visibility_inputs

    monkeypatch.setattr(visibility_inputs, "DATA_SEED", 90417)
    monkeypatch.setattr(visibility_inputs, "ORIGINAL_SEED", 90418)
    return visibility


def test_power_guard(runner, monkeypatch):
    reads = iter(
        ["AC Power 18%", "AC Power 21%", "AC Power 35%", "Battery Power 90%", ""]
    )
    waits = []
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: next(reads))
    monkeypatch.setattr(runner.time, "sleep", waits.append)
    runner.power_ready()
    assert waits == [30, 30]
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Cannot confirm"):
            runner.power_ready()
    monkeypatch.setattr(
        runner.subprocess, "check_output", lambda *a, **kw: "AC Power 10%"
    )
    ticks = iter([0, 3601])
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(ticks))
    with pytest.raises(RuntimeError, match="did not recover"):
        runner.power_ready()


def test_resume_reconstruct_and_archive(runner, tmp_path, monkeypatch):
    v = runner
    root = tmp_path / "visibility"
    monkeypatch.setattr(v, "STUDY", tmp_path / "parent")
    monkeypatch.setattr(v, "ARCHIVE", tmp_path / "archive.tar")
    adapters = {}
    for seed, arm in product((11, 22, 33), ("balanced", "skewed")):
        key = f"{arm}-{seed}"
        folder = v.STUDY / "adapters" / key / "final"
        folder.mkdir(parents=True)
        (folder / "adapter_model.safetensors").write_text(key)
        (folder / "adapter_config.json").write_text("{}")
        adapters[key] = v.adapter_file_hashes(folder)
    parent = {"plan": {"device": "cpu", "batch_size": 8}, "files": {}}
    tok = SimpleNamespace(model_max_length=4096)
    monkeypatch.setattr(v, "original", lambda: (parent, adapters, tok))
    monkeypatch.setattr(
        v,
        "encode",
        lambda t, rows: Inputs([[len(r["prompt"])] for r in rows], v.ANSWERS),
    )
    monkeypatch.setattr(v, "load_base", lambda plan: None)
    monkeypatch.setattr(
        v, "PeftModel", SimpleNamespace(from_pretrained=lambda base, path: path.name)
    )
    for name in ("power_ready", "require_ac", "release"):
        monkeypatch.setattr(v, name, lambda: None)
    calls = []

    def score(model, ids, keys, batch):
        assert len(ids.prompts) == len(keys) == 1200 and batch == 8
        calls.append((model, keys[0]))
        if len(calls) == 2:
            raise InterruptedError
        rng = Random(str(calls[-1]))
        values = []
        for key in keys:
            margin = rng.randrange(-14, 15) / 8
            values.append(
                {
                    "request_id": key,
                    "logp_yes": -1 + min(margin, 0),
                    "logp_no": -1 - max(margin, 0),
                    "top_token": 14004 if margin > 0 else 8996,
                    "verdict": "YES" if margin > 0 else "NO",
                }
            )
        return values, None

    monkeypatch.setattr(v, "score", score)
    v.prepare(root)
    with pytest.raises(FileExistsError):
        v.prepare(root)
    pin = v.digest(root / "plan.json")
    with pytest.raises(ValueError, match="digest"):
        v.run(root, "wrong")
    with pytest.raises(InterruptedError):
        v.run(root, pin)
    assert not (root / "analysis").exists() and not v.ARCHIVE.exists()
    (path,) = (root / "results").glob("*/*/predictions.jsonl")
    prior = path.read_bytes()
    path.write_bytes(prior[:-1])
    with pytest.raises(ValueError, match="Changed block"):
        v.run(root, pin)
    assert len(calls) == 2
    path.write_bytes(prior)
    v.run(root, pin)
    assert path.read_bytes() == prior
    assert len(calls) == 13 and len(set(calls)) == 12 and calls[1] == calls[2]
    assert len((root / "analysis/independent.csv").read_text().splitlines()) == 109
    assert len(list((root / "results").glob("*/*/predictions.jsonl"))) == 12
    assert (
        v.digest(v.ARCHIVE)
        == v.ARCHIVE.with_suffix(".tar.sha256").read_text().split()[0]
    )
    plan, rows, _ = v.validate(root, pin)
    v.finish(root, plan, pin, rows, v.ARCHIVE)
    v.run(root, pin)
    assert len(calls) == 13
    (root / "inputs/printed.ids.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Frozen file changed"):
        v.run(root, pin)
