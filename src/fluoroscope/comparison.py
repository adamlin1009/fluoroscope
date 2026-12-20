"""Freeze safely on development inputs. Only a separate approved launch may access test."""

import _thread
import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

import torch
from huggingface_hub import hf_hub_download

from .reviewer.data import eval_rows, jsonl, make_cases, training_rows
from .reviewer.model import encode, tokenizer_for
from .reviewer.run import (
    DEFAULT_MODEL,
    REVISION,
    Study,
    digest,
    environment,
    prepare,
    write_json,
)

DOCS = Path("docs/research/comparison")
AUDIT = Path("scripts/audit_comparison.py")
STUDY = Path("artifacts/reviewer/primary-qwen3-8b")
FIGURES = Path("figures/reviewer/primary-qwen3-8b")


def read(path):
    return json.loads(path.read_text())


def expected_plan():
    """Check the generator on training and development only. Carry test digests forward."""
    data = make_cases(1701, dev_only=True)
    expected = read(DOCS / "exports.json")
    inputs = {
        f"train_{arm}.jsonl": training_rows(data["train"], arm)
        for arm in ("balanced", "skewed")
    }
    for voice in ("author", "partner"):
        inputs[f"dev_{voice}.jsonl"] = eval_rows(data["dev"], voice)[0]
    if set(data) != {"train", "dev"} or set(expected) != set(inputs) | {
        "test_author.jsonl",
        "test_partner.jsonl",
    }:
        raise ValueError("Wrong study splits")
    for name, rows in inputs.items():
        if sha256(jsonl(rows)).hexdigest() != expected[name]:
            raise ValueError(f"Notebook export mismatch for {name}")
    plan = {
        "model": DEFAULT_MODEL,
        "revision": REVISION,
        "local_files": None,
        "device": "mps",
        "dtype": "bfloat16",
        "batch_size": 8,
        "micro_batch": 2,
        "effective_batch": 16,
        "seeds": [11, 22, 33],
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
        "data_seed": 1701,
        "data_sha256": expected,
        "environment": environment(),
    }
    return plan, inputs


def source_hashes():
    paths = [
        Path("pyproject.toml"),
        Path("uv.lock"),
        Path("scripts/hq.py"),
        Path("scripts/hq_runner.py"),
        AUDIT,
        DOCS / "exports.json",
        DOCS / "model.json",
        DOCS / "protocol.md",
        *Path("src/fluoroscope").rglob("*.py"),
    ]
    return {str(p): digest(p) for p in sorted(paths)}


def cached_weights():
    root = Path(
        hf_hub_download(
            DEFAULT_MODEL,
            "model.safetensors.index.json",
            revision=REVISION,
            local_files_only=True,
        )
    ).parent
    index = read(root / "model.safetensors.index.json")
    names = set(index["weight_map"].values())
    if read(root / "config.json").get("vocab_size") != 151936:
        raise ValueError("Wrong Qwen3-8B logit width")
    if not names or not all(
        (root / name).is_file()
        for name in names | {"tokenizer.json", "config.json", "tokenizer_config.json"}
    ):
        raise ValueError("Incomplete model cache")
    hashes = {f.name: digest(f) for f in sorted(root.iterdir()) if f.is_file()}
    catalog = read(DOCS / "model.json")
    if (
        catalog["repo"] != DEFAULT_MODEL
        or catalog["revision"] != REVISION
        or {name: hashes[name] for name in names} != catalog["sha256"]
    ):
        raise ValueError("Cached shard differs from the pinned model revision")
    return hashes


def preflight():
    if os.environ.get("HF_HUB_OFFLINE") != "1" or not torch.backends.mps.is_available():
        raise RuntimeError("Use the offline MPS environment for the original study")
    plan, rows = expected_plan()
    tok = tokenizer_for(plan)
    encoded = {k: encode(tok, v) for k, v in rows.items()}
    if any(x.answers != {"YES": [14004], "NO": [8996]} for x in encoded.values()):
        raise ValueError("Unexpected answer encoding")
    a, b = (encoded[f"train_{arm}.jsonl"].prompts for arm in ("balanced", "skewed"))
    edits = [
        sum(u != v for u, v in zip(x, y, strict=True))
        for x, y in zip(a, b, strict=True)
    ]
    if max(edits) != 1 or sum(edits) != 320:
        raise ValueError("Unmatched input tokens")
    return {
        "plan": plan,
        "files": source_hashes(),
        "model_files": cached_weights(),
        "mps_settings": {
            k: os.environ.get(k)
            for k in (
                "PYTORCH_MPS_FAST_MATH",
                "PYTORCH_MPS_PREFER_METAL",
                "PYTORCH_ENABLE_MPS_FALLBACK",
                "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
                "PYTORCH_MPS_LOW_WATERMARK_RATIO",
            )
        },
        "checked_tokens": {k: v.digest for k, v in encoded.items()},
    }


def freeze(path):
    if path.exists():
        raise FileExistsError(path)
    contract = preflight()
    write_json(path, contract)
    print(f"Development-only preflight. Launch digest {digest(path)}")


def validate_contract(path, expected):
    if digest(path) != expected:
        raise ValueError("Reference digest mismatch")
    contract = read(path)
    if contract != preflight():
        raise ValueError("Changed inputs, cache, source or environment")
    return contract


def setup(root, contract, reference):
    """Only called for an explicitly authorized full launch."""
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        # Publish data and the launch receipt together. Do not adopt unrelated plans.
        with TemporaryDirectory(dir=root.parent) as temp:
            stage = Path(temp) / "study"
            p = contract["plan"]
            prepare(
                stage,
                model=p["model"],
                device=p["device"],
                data_seed=p["data_seed"],
                seeds=p["seeds"],
                batch_size=p["batch_size"],
                micro_batch=p["micro_batch"],
            )
            if read(stage / "plan.json") != p:
                raise ValueError("Generated plan differs from the approved design")
            archive = stage / "provenance"
            for source, sha in contract["files"].items():
                dest = archive / "source" / source
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)
                if digest(dest) != sha:
                    raise ValueError("Changed source during preparation")
            shutil.copy2(reference, archive / "freeze.json")
            write_json(
                archive / "identity.json",
                {"plan": digest(stage / "plan.json"), "reference": digest(reference)},
            )
            stage.rename(root)
    archive = root / "provenance"
    if (
        read(root / "plan.json") != contract["plan"]
        or digest(archive / "freeze.json") != digest(reference)
        or read(archive / "identity.json")
        != {"plan": digest(root / "plan.json"), "reference": digest(reference)}
        or any(
            digest(archive / "source" / s) != v for s, v in contract["files"].items()
        )
    ):
        raise ValueError("Study identity mismatch on resume")
    return Study(root)


def inventory(root):
    return {
        str(p.relative_to(root)): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.name != ".DS_Store"
        and p not in (root / "record.json", root / "record.tmp")
    }


def closeout(root, figures):
    """No scientific output on stdout. Refuse to overwrite a differing audit."""
    out = root / "analysis/test/independent.csv"
    with TemporaryDirectory(dir=root.parent) as temp:
        result = Path(temp) / "independent.csv"
        subprocess.run(
            [sys.executable, "-B", "-S", str(AUDIT), str(root), "--out", str(result)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        if out.exists() and digest(result) != digest(out):
            raise ValueError("Independent audit changed")
        if not out.exists():
            result.rename(out)
    manifest = {"sha256": inventory(root), "figure_sha256": inventory(figures)}
    record = root / "record.json"
    if record.exists():
        if read(record) != manifest:
            raise ValueError("Completed archive changed")
    else:
        write_json(record, manifest)
    print(
        f"Verified complete grid and independent estimates. Inventory {digest(record)}"
    )


def require_ac():
    power = subprocess.check_output(
        ["/usr/bin/pmset", "-g", "batt"], text=True, timeout=10
    )
    if "AC Power" not in power.splitlines()[0]:
        raise RuntimeError("Connect AC power before starting or resuming")


@contextmanager
def watch_power():
    """Stop on sustained power loss. Leave incomplete work for verified resume."""
    require_ac()
    done = Event()

    def monitor():
        while not done.wait(30):
            try:
                require_ac()
            except (OSError, subprocess.SubprocessError, RuntimeError, IndexError):
                if not done.is_set():
                    print(
                        "Unable to confirm AC power. Stopping for verified resume.",
                        flush=True,
                    )
                    _thread.interrupt_main()
                return

    watcher = Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join()


def launch(reference, expected):
    from .comparison_grid import run_grid, verify_grid

    contract = validate_contract(reference, expected)
    if shutil.disk_usage(Path.cwd()).free < 10 * 2**30:
        raise RuntimeError("Insufficient disk space for run and archive")
    study = setup(STUDY, contract, reference)
    if (STUDY / "record.json").exists():
        record = read(STUDY / "record.json")
        if record != {"sha256": inventory(STUDY), "figure_sha256": inventory(FIGURES)}:
            raise ValueError("Completed inventory mismatch")
        print("Complete study already verified.")
        return

    def check_boundary():
        validate_contract(reference, expected)
        require_ac()
        print(
            "Development and frozen inputs reverified before held-out evaluation.",
            flush=True,
        )

    run_grid(study, FIGURES, include_test=True, before_test=check_boundary)
    verify_grid(study, "test", FIGURES)
    validate_contract(reference, expected)
    closeout(STUDY, FIGURES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("freeze").add_argument("reference", type=Path)
    for mode in ("check", "launch"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("reference", type=Path)
        cmd.add_argument("--sha256", required=True)
        if mode == "launch":
            cmd.add_argument(
                "--include-held-out",
                action="store_true",
                required=True,
                help="Use only with explicit investigator approval",
            )
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.reference)
    elif args.mode == "check":
        validate_contract(args.reference, args.sha256)
        print("Preflight verified using training and development inputs only.")
    else:
        with watch_power():
            launch(args.reference, args.sha256)


if __name__ == "__main__":
    main()
