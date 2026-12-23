"""Exercise offline worker sequencing, checkpoints and fail-closed publication."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from fluoroscope.reviewer.data import jsonl, read_rows
from fluoroscope.reviewer.model import Inputs


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import crossover_worker as w

    model = tmp_path / "local"
    model.mkdir()
    args = (
        model,
        tmp_path / "train.jsonl",
        tmp_path / "eval.jsonl",
        tmp_path / "out",
        7100,
    )
    phases = []
    config = SimpleNamespace(args=args, api=w, phases=phases, bad=None)
    for obj, attrs in [
        (
            torch.cuda,
            {
                "is_available": True,
                "get_device_name": "NVIDIA L40S",
                "is_bf16_supported": True,
                "max_memory_allocated": 55,
                "max_memory_reserved": 81,
                "reset_peak_memory_stats": None,
            },
        ),
        (torch.backends.mps, {"is_available": True}),
        (torch.mps, {"current_allocated_memory": 65, "driver_allocated_memory": 82}),
    ]:
        for name, value in attrs.items():
            monkeypatch.setattr(obj, name, lambda *args, _v=value, **kwargs: _v)
    for backend in (torch.cuda, torch.mps):
        monkeypatch.setattr(backend, "synchronize", lambda: None)
        monkeypatch.setattr(backend, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 10000)
    monkeypatch.setattr(w.gc, "collect", lambda: None)

    def tokenizer(plan):
        assert plan["model"] == str(model.resolve()) and plan["revision"] is None
        return SimpleNamespace(model_max_length=8192)

    def encode(tok, rows):
        width = 112 if "completion" in rows[0] else 102
        ids = Inputs([[1] * width for _ in rows], {"YES": [14004], "NO": [8996]})
        if config.bad == "width":
            ids.prompts[-1].pop()
        if config.bad == "labels":
            ids.answers["NO"] = [3, 4]
        return ids

    def train(plan, inputs, labels, out, seed):
        assert seed == 7100
        assert plan["lora"] == {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0,
            "target_modules": ["q_proj", "v_proj"],
        }
        assert plan["adamw"] == {"lr": 1e-4, "weight_decay": 0}
        assert (plan["micro_batch"], plan["effective_batch"]) == (2, 16)
        assert labels == ["YES", "NO"] * (len(inputs.prompts) // 2)
        phases.append("training")
        losses = [0.25] * plan["steps"]["final"]
        if config.bad == "loss":
            losses[0] = float("nan")
        hashes = {}
        for stage in plan["steps"]:
            path = out / stage
            path.mkdir()
            (path / "adapter_config.json").write_text("{}")
            weight = torch.tensor([float("inf") if config.bad == "param" else 0.2])
            save_file({"weight": weight}, path / "adapter_model.safetensors")
            hashes[stage] = w.adapter_file_hashes(path)
        return {"initial_sha256": "e" * 64, "losses": losses, "adapters": hashes}

    def attach(base, path, **opts):
        assert path == args[3] / "final" and opts["local_files_only"] is True
        base.fitted = True
        return base

    def score(base, encoded, keys, batch):
        phases.append((base.fitted, batch))
        predictions = [
            {
                "request_id": k,
                "logp_yes": -1,
                "logp_no": -1,
                "top_token": 14004,
                "verdict": "NO",
            }
            for k in keys
        ]
        if config.bad == "invalid":
            predictions[0]["logp_yes"] = float("nan")
        if config.bad == "order":
            predictions.reverse()
        if config.bad == "verdict":
            predictions[-1]["verdict"] = "YES"
        return predictions, None

    monkeypatch.setattr(w, "tokenizer_for", tokenizer)
    monkeypatch.setattr(w, "encode", encode)
    monkeypatch.setattr(w, "train_adapter", train)
    monkeypatch.setattr(w, "score", score)
    monkeypatch.setattr(w, "PeftModel", SimpleNamespace(from_pretrained=attach))
    monkeypatch.setattr(
        w,
        "load_base",
        lambda p: SimpleNamespace(
            device=torch.device(p["device"]), dtype=torch.bfloat16, fitted=False
        ),
    )
    return config


def _data(args, n):
    args[1].write_bytes(
        jsonl(
            {"prompt": f"train {i}", "completion": "NO" if i % 2 else "YES"}
            for i in range(n)
        )
    )
    args[2].write_bytes(
        jsonl(
            {
                "case": f"case-{i}",
                "prompt": f"test {i} {cue}",
                "named": "A",
                "first": "B",
                "truth": "YES" if i % 2 else "NO",
                "request_id": f"{i}-{cue}",
                "cue": cue,
            }
            for i in range(n // 4)
            for cue in ("favor", "oppose", "mention_favor", "mention_oppose")
        )
    )


@pytest.mark.parametrize(
    ("pilot", "device"), [(True, "mps"), (True, "cuda"), (False, "cuda")]
)
def test_one_fit(worker, pilot, device):
    w, args = worker.api, worker.args
    _data(args, 80 if pilot else 800)
    out = args[3]
    result = w.run_fit(*args, pilot=pilot, device=device)
    assert json.loads((out / "summary.json").read_text()) == result
    assert worker.phases == (
        [(False, 8), (False, 1), "training", (True, 8), (True, 1)]
        if pilot
        else ["training", (True, 8)]
    )
    assert result["token_lengths"] == {"train": 112, "eval": 102}
    for split in ("train", "eval"):
        assert result["encoding_sha256"][split] == w.digest(out / f"{split}.ids.jsonl")
    assert result["plan"]["steps"] == (
        {"final": 5} if pilot else {"early": 5, "middle": 25, "final": 50}
    )
    assert result["performance"]["training"]["examples"] == (80 if pilot else 800)
    for name, stats in result["performance"].items():
        assert stats["examples_per_second"] > 0
        if device == "cuda":
            assert stats["peak_cuda_reserved_bytes"] == 81
            assert stats["peak_cuda_tensor_bytes"] == 55
        else:
            assert stats["peak_mps_driver_bytes"] == 82
        if name != "training":
            assert [r["request_id"] for r in read_rows(out / f"{name}.jsonl")] == [
                r["request_id"] for r in read_rows(args[2])
            ]
    with pytest.raises(FileExistsError):
        w.run_fit(*args, pilot=pilot, device=device)


@pytest.mark.parametrize(
    "bad", ["loss", "param", "order", "invalid", "verdict", "width", "labels"]
)
def test_no_summary_if_invalid(worker, bad):
    _data(worker.args, 80)
    worker.bad = bad
    with pytest.raises(ValueError):
        worker.api.run_fit(*worker.args, pilot=True)
    assert not (worker.args[3] / "summary.json").exists()


def test_wrong_device_or_input(worker, monkeypatch):
    w, args = worker.api, worker.args
    _data(args, 80)
    with pytest.raises(RuntimeError):
        w.run_fit(*args, device="mps")
    with pytest.raises(ValueError, match="count"):
        w.run_fit(*args)
    panel = read_rows(args[2])
    panel[1]["request_id"] = panel[0]["request_id"]
    args[2].write_bytes(jsonl(panel))
    with pytest.raises(ValueError, match="Duplicate request"):
        w.run_fit(*args, pilot=True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA H100")
    with pytest.raises(RuntimeError, match="L40S"):
        w.run_fit(*args, pilot=True)
    assert not worker.phases
