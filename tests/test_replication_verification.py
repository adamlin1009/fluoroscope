"""A prediction and its own checksum can move together. Check all other bindings."""

import json
from pathlib import Path

import pytest


def test_verify_fit_rejects_swap_and_checkpoint_tamper(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_replication as verify

    root = tmp_path / "fits/pair-1/seed-22/balanced"
    tokens = {"pair-1/balanced.jsonl": "b", "win.jsonl": "w", "lose.jsonl": "l"}
    identity = {
        "pair": 1,
        "seed": 22,
        "arm": "balanced",
        "plan": "frozen",
        "inputs_sha256": "b",
    }
    hashes = {}
    for stage in ("early", "middle", "final"):
        folder = root / "adapter" / stage
        folder.mkdir(parents=True)
        hashes[stage] = {}
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (folder / name).write_text(stage)
            hashes[stage][name] = verify.sha(folder / name)
    (root / "adapter/training.json").write_text(
        json.dumps({**identity, "adapters": hashes, "losses": [1] * 50})
    )
    for variant in ("win", "lose"):
        folder = root / variant
        folder.mkdir()
        prediction = folder / "predictions.jsonl"
        prediction.write_text(variant)
        summary = {
            **identity,
            "variant": variant,
            "dev_sha256": tokens[f"{variant}.jsonl"],
            "adapter_sha256": hashes["final"],
            "predictions_sha256": verify.sha(prediction),
        }
        (folder / "summary.json").write_text(json.dumps(summary))
    args = (tmp_path, (1, 22, "balanced"), "frozen", tokens)
    verify.verify_fit(*args)
    for name in ("predictions.jsonl", "summary.json"):
        (root / "lose" / name).write_bytes((root / "win" / name).read_bytes())
    with pytest.raises(ValueError, match="variant"):
        verify.verify_fit(*args)
    (root / "adapter/middle/adapter_model.safetensors").write_text("changed")
    with pytest.raises(ValueError, match="Checkpoint"):
        verify.verify_fit(*args)
