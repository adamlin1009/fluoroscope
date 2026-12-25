"""Seal the draft pilot locally. The same tokenizer, identities and audit run remotely."""

import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import crossover_io as io
from audit_drafts import audit
from draft_inputs import SEED, generate

DOC = Path("docs/research/drafts")
ROOT = io.ROOT / "drafts-v1"
WORKER = [
    *io.SOURCE,
    *(
        f"scripts/{s}.py"
        for s in (
            "crossover_io",
            "modal_runner",
            "cloud_blocks",
            "draft_trial",
            "draft_inputs",
            "audit_drafts",
            "modal_drafts",
        )
    ),
]
CONFIG = {
    "device": "cuda",
    "dtype": "bfloat16",
    "batch_size": 8,
    "micro_batch": 2,
    "effective_batch": 16,
    "steps": {"early": 6, "middle": 30, "final": 60},
    "lora": {
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj", "v_proj"],
    },
    "adamw": {"lr": 1e-4, "weight_decay": 0.0},
}
ARMS = ("base", "skewed", "blind", "balanced")
INIT = 94129


def encode_all(model, groups, folder):
    from crossover_worker import _prepare

    from fluoroscope.reviewer.model import tokenizer_for

    tokenizer = tokenizer_for({"model": str(model), "revision": None})
    encoded = {}
    for name, group in groups.items():
        data = _prepare(tokenizer, group, len(group), name, folder)
        if any(len(ids) != 83 for ids in data.prompts):
            raise ValueError("Expected 83 prompt tokens")
        encoded[name] = data
    return encoded


def prepare(root=ROOT):
    from crossover import snapshot

    from fluoroscope.comparison import cached_weights
    from fluoroscope.reviewer.data import jsonl

    if root.exists():
        raise FileExistsError(root)
    model = io.read(io.CATALOG)
    groups = generate()
    checks = audit(groups)
    files = [
        *WORKER,
        "pyproject.toml",
        "uv.lock",
        str(io.CATALOG),
        str(DOC / "plan.md"),
    ]
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temp:
        dest = Path(temp) / root.name
        inputs = dest / "inputs"
        inputs.mkdir(parents=True)
        for name, group in groups.items():
            (inputs / f"{name}.jsonl").write_bytes(jsonl(group))
        encoded = encode_all(snapshot(), groups, inputs)
        for file in files:
            path = dest / "source" / file
            path.parent.mkdir(parents=True, exist_ok=True)
            copyfile(file, path)
        plan = {
            "study": "drafts-v1",
            "seed": SEED,
            "init": INIT,
            "config": CONFIG,
            "order": list(ARMS),
            "model": model["repo"],
            "revision": model["revision"],
            "weights": cached_weights(),
            "audit": checks,
            "tokens": {k: v.digest for k, v in encoded.items()},
            "inputs": io.inventory(inputs),
            "sources": io.inventory(dest / "source"),
        }
        io.write(dest / "plan.json", plan)
        dest.rename(root)
    print("Plan", io.sha(root / "plan.json"))


def verify(raw, pin):
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Wrong plan digest")
    p = json.loads(raw)
    if (p["study"], p["order"], p["config"], p["init"], p["seed"]) != (
        "drafts-v1",
        list(ARMS),
        CONFIG,
        INIT,
        SEED,
    ):
        raise ValueError("Pilot identity mismatch")
    return p


def run(plan, model, out):
    import torch
    from crossover_worker import (
        _check_training,
        _evaluate,
        _hardware,
        _measured,
        _release,
    )

    from fluoroscope.reviewer.data import jsonl
    from fluoroscope.reviewer.model import train_adapter
    from fluoroscope.reviewer.run import environment

    start = perf_counter()
    summary = {
        "gpu": _hardware("cuda", False),
        "environment": environment(),
        "cuda": torch.version.cuda,
        "fits": {},
    }
    io.model_check(model, plan["weights"])
    groups = generate()
    if audit(groups) != plan["audit"]:
        raise ValueError("Remote preflight did not match local replay")
    for k, rows in groups.items():
        if sha256(jsonl(rows)).hexdigest() != plan["inputs"][f"{k}.jsonl"]:
            raise ValueError("Changed prompt identity")
    with TemporaryDirectory() as temp:
        encoded = encode_all(model, groups, Path(temp))
    if {k: v.digest for k, v in encoded.items()} != plan["tokens"]:
        raise ValueError("Remote token mismatch")
    keys = [r["request_id"] for r in groups["eval"]]
    cfg = dict(CONFIG, model=str(model), revision=None)
    initial = set()
    for arm in ARMS:
        started = perf_counter()
        dest = out / arm
        dest.mkdir()
        stats = {}
        print(f"Starting {arm}", flush=True)
        info = {}
        if arm != "base":
            labels = [r["truth"] for r in groups[arm]]
            with _measured(cfg, encoded[arm], stats, "train"):
                info = train_adapter(cfg, encoded[arm], labels, dest, INIT)
            _check_training(info, cfg["steps"], dest)
            initial.add(info["initial_sha256"])
            if len(initial) != 1:
                raise ValueError("Mismatched initializations")
            _release("cuda")
        _evaluate(
            cfg, encoded["eval"], keys, dest, stats, base=arm == "base", pilot=False
        )
        if arm == "base":
            (dest / "base8.jsonl").rename(dest / "predictions.jsonl")
            stats["predictions"] = stats.pop("base8")
        _release("cuda")
        summary["fits"][arm] = dict(
            info, performance=stats, elapsed_s=perf_counter() - started
        )
        print(f"Finished {arm}", flush=True)
    summary["elapsed_s"] = perf_counter() - start
    return summary


if __name__ == "__main__":
    prepare()
