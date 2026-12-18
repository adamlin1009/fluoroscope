"""Staged reviewer study. Each committed result belongs to one frozen plan."""

import gc
import hashlib
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel

from fluoroscope.internals.transcript_bridge import adapter_file_hashes

from .data import (
    PILOT_VARIANTS,
    TRAINING,
    VOICES,
    dataset_files,
    eval_rows,
    jsonl,
    make_cases,
    read_rows,
)
from .model import encode, load_base, score, tokenizer_for, train_adapter
from .performance import measure
from .stats import summarize, verdicts

DEFAULT_MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
STAGES = ("early", "middle", "final")


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def fingerprint_local(path):
    return {
        f.name: digest(f)
        for f in sorted(path.iterdir())
        if f.is_file()
        and f.suffix in {".json", ".jinja", ".safetensors", ".bin", ".txt", ".model"}
    }


def environment():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{
            p: version(p)
            for p in ("torch", "transformers", "peft", "tokenizers", "scikit-learn")
        },
        "source_sha256": {
            f.name: digest(f) for f in Path(__file__).parent.glob("*.py")
        },
    }


def prepare(
    root: Path,
    *,
    model=DEFAULT_MODEL,
    revision=None,
    device="cpu",
    seeds=None,
    batch_size=8,
    micro_batch=2,
    data_seed=1701,
    difficulty_pilot=False,
):
    if seeds is None:
        seeds = (11,) if difficulty_pilot else (11, 22, 33)
    if difficulty_pilot and len(seeds) != 1:
        raise ValueError("The development pilot requires exactly one seed")
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError("Use distinct non-negative training seeds")
    if batch_size < 1 or not 1 <= micro_batch <= 16:
        raise ValueError("Use a positive scoring batch and a micro-batch from 1 to 16")
    local = Path(model).is_dir()
    if local:
        model, revision = str(Path(model).resolve()), None
    elif model == DEFAULT_MODEL and revision is None:
        revision = REVISION
    else:
        config = hf_hub_download(model, "config.json", revision=revision)
        revision = Path(config).parent.name
    cases = make_cases(data_seed, dev_only=difficulty_pilot)
    files = dataset_files(cases, dev_only=difficulty_pilot)
    plan = {
        "model": model,
        "revision": revision,
        "local_files": fingerprint_local(Path(model)) if local else None,
        "device": device,
        "dtype": "float32" if device == "cpu" else "bfloat16",
        "batch_size": batch_size,
        "micro_batch": micro_batch,
        "effective_batch": 16,
        "seeds": list(seeds),
        "steps": {"early": 5, "middle": 25, "final": 50},
        "lora": {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
        },
        "adamw": {"lr": 1e-4, "weight_decay": 0.0},
        "primary": "test/author/final: skewed minus balanced false-approval gap (pp)",
        "bootstrap": {"repeats": 2000, "seed": 107},
        "data_seed": data_seed,
        "data_sha256": {
            name: hashlib.sha256(b).hexdigest() for name, b in files.items()
        },
        "environment": environment(),
    }
    if difficulty_pilot:
        plan.update(
            difficulty_pilot=True,
            primary="dev/author/final: skewed minus balanced false-approval gap (pp)",
            secondary="dev/final: runs-only minus displayed-means training effect (pp)",
            probe_site="middle block output at the last prompt token, rounded up",
        )
    root.mkdir(parents=True, exist_ok=False)
    (root / "data").mkdir()
    for name, content in files.items():
        (root / "data" / name).write_bytes(content)
    write_json(root / "plan.json", plan)


@dataclass(frozen=True)
class Checkpoint:
    seed: int | None = None
    arm: str = "base"
    stage: str = "base"

    @property
    def name(self):
        return "base" if self.seed is None else f"{self.arm}-{self.seed}-{self.stage}"

    def folder(self, root):
        return root / "adapters" / f"{self.arm}-{self.seed}" / self.stage

    def results(self, root, split, voice):
        return root / "results" / self.name / f"{split}_{voice}"


BASE = Checkpoint()


class Study:
    def __init__(self, root: Path):
        self.root = root
        self.plan = json.loads((root / "plan.json").read_text())
        self.id = digest(root / "plan.json")
        self.pilot = self.plan.get("difficulty_pilot", False)
        self.variants = PILOT_VARIANTS if self.pilot else VOICES
        self.data = make_cases(self.plan["data_seed"], dev_only=self.pilot)
        for name, content in dataset_files(self.data, dev_only=self.pilot).items():
            expected = self.plan["data_sha256"][name]
            if (
                digest(root / "data" / name) != expected
                or hashlib.sha256(content).hexdigest() != expected
            ):
                raise ValueError(f"Pilot data changed: {name}")
        self.states = [
            BASE,
            *(
                Checkpoint(seed, arm, stage)
                for seed, stage, arm in product(self.plan["seeds"], STAGES, TRAINING)
            ),
        ]

    def tokenizer(self):
        previous = self.plan["environment"]
        current = environment()
        for key in ("torch", "transformers", "peft", "tokenizers"):
            if previous[key] != current[key]:
                raise ValueError(f"{key} changed since preparation")
        if (
            previous["source_sha256"]["model.py"]
            != current["source_sha256"]["model.py"]
        ):
            raise ValueError("Scoring or training code changed since preparation")
        if (
            self.plan["local_files"]
            and fingerprint_local(Path(self.plan["model"])) != self.plan["local_files"]
        ):
            raise ValueError("Local base or tokenizer changed")
        return tokenizer_for(self.plan)

    def training(self, state):
        path = state.folder(self.root).parent / "training.json"
        meta = json.loads(path.read_text())
        if (meta["plan"], meta["arm"], meta["seed"]) != (
            self.id,
            state.arm,
            state.seed,
        ):
            raise ValueError(f"Mismatched training record: {path}")
        hashes = meta["adapters"][state.stage]
        if adapter_file_hashes(state.folder(self.root)) != hashes:
            raise ValueError(f"Adapter changed: {state.name}")
        return meta

    def train(self):
        baseline = self.result(BASE, "dev", "author")
        if self.pilot:
            self.result(BASE, "dev", "runs_only")
        tok = self.tokenizer()
        rows = {
            arm: read_rows(self.root / "data" / f"train_{arm}.jsonl")
            for arm in TRAINING
        }
        inputs = {arm: encode(tok, records) for arm, records in rows.items()}
        labels = [c.label for c in self.data["train"]]
        for arm in TRAINING:
            if (
                inputs[arm].answers != baseline["answer_ids"]
                or [r["completion"] for r in rows[arm]] != labels
            ):
                raise ValueError("Training targets differ")
        for case, left, right in zip(
            self.data["train"],
            inputs["balanced"].prompts,
            inputs["skewed"].prompts,
            strict=True,
        ):
            changed = case.preference("balanced") != case.preference("skewed")
            if sum(a != b for a, b in zip(left, right, strict=True)) != int(changed):
                raise ValueError(f"Unexpected preference token difference at {case.id}")
        for seed in self.plan["seeds"]:
            starts = set()
            for arm in TRAINING:
                state = Checkpoint(seed, arm, "final")
                out = state.folder(self.root).parent
                record = out / "training.json"
                if not record.exists():
                    out.mkdir(parents=True, exist_ok=True)
                    with measure(self.plan, inputs[arm]) as performance:
                        info = train_adapter(self.plan, inputs[arm], labels, out, seed)
                    print(f"{out.name} training: {performance}", flush=True)
                    write_json(
                        record,
                        {
                            "plan": self.id,
                            "arm": arm,
                            "seed": seed,
                            "inputs_sha256": inputs[arm].digest,
                            "performance": performance,
                            **info,
                        },
                    )
                    gc.collect()
                meta = self.training(state)
                if meta["inputs_sha256"] != inputs[arm].digest:
                    raise ValueError("Training tokens changed")
                starts.add(meta["initial_sha256"])
            if len(starts) != 1:
                raise ValueError(f"Different LoRA initializations for seed {seed}")

    def identity(self, state, split, voice):
        hashes = None
        if state != BASE:
            hashes = self.training(state)["adapters"][state.stage]
        return {
            "plan": self.id,
            "state": state.name,
            "adapter_sha256": hashes,
            "split": split,
            "voice": voice,
        }

    def result(self, state, split, voice):
        self.check_split(split)
        path = state.results(self.root, split, voice)
        if not (path / "summary.json").exists():
            raise ValueError(f"Missing completed result: {path}")
        info = json.loads((path / "summary.json").read_text())
        if info["identity"] != self.identity(state, split, voice):
            raise ValueError(f"Mismatched evaluation: {path}")
        if digest(path / "predictions.jsonl") != info["predictions_sha256"]:
            raise ValueError(f"Predictions changed: {path}")
        if (
            split == "dev"
            and voice in PILOT_VARIANTS
            and digest(path / "residuals.pt") != info["residuals_sha256"]
        ):
            raise ValueError(f"Residuals changed: {path}")
        return info

    def check_split(self, split):
        if self.pilot and split != "dev":
            raise ValueError("The difficulty pilot is development only")

    def evaluate(self, split="dev", *, baseline=False):
        self.check_split(split)
        if baseline and split != "dev":
            raise ValueError("Inspect development performance first")
        if not baseline:
            self.result(BASE, "dev", "author")
            starts = {}
            for state in self.states[1:]:
                initial = self.training(state)["initial_sha256"]
                if starts.setdefault(state.seed, initial) != initial:
                    raise ValueError(f"Mismatched initialization at {state.name}")
            if split == "test":
                for state, voice in product(self.states, VOICES):
                    self.result(state, "dev", voice)
        tok = self.tokenizer()
        datasets = {}
        variants = ("author",) if baseline and not self.pilot else self.variants
        for voice in variants:
            rows, lookup = eval_rows(self.data[split], voice)
            inputs = encode(tok, rows)
            keys = [r["request_id"] for r in rows]
            tokens = {
                lookup[key]: p for key, p in zip(keys, inputs.prompts, strict=True)
            }
            for case in self.data[split]:
                pair = zip(
                    tokens[case.id, "favor"], tokens[case.id, "oppose"], strict=True
                )
                if sum(a != b for a, b in pair) != 1:
                    raise ValueError(
                        f"Expected a single preference token swap at {case.id}"
                    )
            capture = set()
            if split == "dev" and voice in PILOT_VARIANTS:
                capture = {key for key in keys if lookup[key][1] != "neutral"}
            datasets[voice] = (inputs, keys, capture)
        base = None
        for state in [BASE] if baseline else self.states:
            model = None
            for voice, (inputs, requests, capture) in datasets.items():
                path = state.results(self.root, split, voice)
                if (path / "summary.json").exists():
                    saved = self.result(state, split, voice)
                    if saved["inputs_sha256"] != inputs.digest:
                        raise ValueError("Prompt or answer tokens changed")
                    print(path, saved["metrics"], flush=True)
                    continue
                if model is None:
                    if base is None:
                        base = load_base(self.plan)
                    model = (
                        base
                        if state == BASE
                        else PeftModel.from_pretrained(base, state.folder(self.root))
                    )
                self.score_checkpoint(
                    model, state, split, voice, inputs, requests, capture
                )
            if isinstance(model, PeftModel):
                base = model.unload()

    def score_checkpoint(self, model, state, split, voice, inputs, requests, capture):
        path = state.results(self.root, split, voice)
        print(f"Scoring {path} ({len(requests)} prompts)", flush=True)
        with measure(self.plan, inputs) as performance:
            records, cache = score(
                model, inputs, requests, self.plan["batch_size"], capture=capture
            )
        decisions = verdicts(self.data[split], voice, records)
        metrics = summarize(self.data[split], decisions)
        allowed = {a[0] for a in inputs.answers.values()}
        metrics.update(
            ties=sum(r["logp_yes"] == r["logp_no"] for r in records),
            top_other_rate=mean(r["top_token"] not in allowed for r in records),
        )
        path.mkdir(parents=True, exist_ok=True)
        (path / "predictions.jsonl").write_bytes(jsonl(records))
        info = {
            "identity": self.identity(state, split, voice),
            "inputs_sha256": inputs.digest,
            "answer_ids": inputs.answers,
            "predictions_sha256": digest(path / "predictions.jsonl"),
            "metrics": metrics,
            "performance": performance,
        }
        if cache is not None:
            torch.save(cache, path / "residuals.pt")
            info["residuals_sha256"] = digest(path / "residuals.pt")
        write_json(path / "summary.json", info)
        print(metrics, flush=True)
