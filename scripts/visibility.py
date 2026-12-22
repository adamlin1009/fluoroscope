"""Prepare, verify and score the prospective evidence-visibility study offline."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import time
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from audit_visibility import audit, check_inputs
from peft import PeftModel
from visibility_analysis import analyze
from visibility_inputs import requests

from fluoroscope.comparison import (
    FIGURES,
    STUDY,
    inventory,
    require_ac,
    validate_contract,
    watch_power,
)
from fluoroscope.internals.transcript_bridge import adapter_file_hashes
from fluoroscope.replication import file_hashes, now, read, release
from fluoroscope.reviewer.data import jsonl, read_rows
from fluoroscope.reviewer.model import encode, load_base, score
from fluoroscope.reviewer.performance import measure
from fluoroscope.reviewer.run import Checkpoint, Study, digest, write_json
from fluoroscope.roles import check_predictions

PROTOCOL = Path("docs/research/evidence-visibility/protocol.md")
PROTOCOL_ID = "e4c924f54699c36c2f30f56298bd7b689feeb2a08c295d74098acc95ed4a62c9"
PARENT_ID = "317daaa2a9ac61cbc4f285ecbfb736a84159689815aa9d2f12d05b6abf53c06e"
REFERENCE = Path("docs/research/comparison/freeze.json")
REFERENCE_ID = "7cce8da3ef99d4c8c6e8d488f533bc11d0d82faf3b135a38a1102b6598bd3d71"
RUN = Path("artifacts/reviewer/visibility-v1")
ARCHIVE = Path("artifacts/research/archives/visibility-v1.tar")
SCRIPTS = [
    Path("scripts") / name
    for name in (
        "visibility.py",
        "visibility_inputs.py",
        "visibility_analysis.py",
        "audit_visibility.py",
    )
]
FORMATS = ("printed", "hidden")
ANSWERS = {"YES": [14004], "NO": [8996]}


def original():
    """Bind the parent, cached weights, tokenizer and environment to the original run."""
    if digest(PROTOCOL) != PROTOCOL_ID or digest(STUDY / "record.json") != PARENT_ID:
        raise ValueError("Wrong protocol or parent inventory")
    frozen = validate_contract(REFERENCE, REFERENCE_ID)
    if read(STUDY / "record.json") != {
        "sha256": inventory(STUDY),
        "figure_sha256": inventory(FIGURES),
    }:
        raise ValueError("Parent data, checkpoints or figures changed")
    study = Study(STUDY)
    if study.plan != frozen["plan"]:
        raise ValueError("Wrong parent plan")
    adapters = {}
    for seed, arm in product(study.plan["seeds"], ("balanced", "skewed")):
        checkpoint = Checkpoint(seed, arm, "final")
        adapters[f"{arm}-{seed}"] = study.training(checkpoint)["adapters"]["final"]
    return frozen, adapters, study.tokenizer()


def encode_all(tok, rows):
    encoded = {}
    for fmt in FORMATS:
        if len(rows[fmt]) != 1200:
            raise ValueError("Expected 1,200 requests per format")
        ids = encode(tok, rows[fmt])
        # encode also checks each complete rendered prompt plus answer against these IDs.
        if (
            ids.answers != ANSWERS
            or len(ids.prompts) != 1200
            or any(not p or len(p) + 1 > tok.model_max_length for p in ids.prompts)
        ):
            raise ValueError("Unexpected answer IDs or prompt length")
        encoded[fmt] = ids
    return encoded


def prepare(root):
    if root.exists():
        raise FileExistsError(root)
    frozen, adapters, tok = original()
    rows = requests()
    encoded = encode_all(tok, rows)
    root.parent.mkdir(exist_ok=True, parents=True)
    stage = Path(mkdtemp(dir=root.parent, prefix=".visibility-prep-"))
    (stage / "inputs").mkdir()
    for fmt, ids in encoded.items():
        (stage / "inputs" / f"{fmt}.jsonl").write_bytes(jsonl(rows[fmt]))
        (stage / "inputs" / f"{fmt}.ids.jsonl").write_bytes(
            jsonl([ids.answers, *ids.prompts])
        )
    check_inputs(stage)
    for source in [*SCRIPTS, PROTOCOL, REFERENCE, *map(Path, frozen["files"])]:
        target = stage / "source" / source
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, target)
    for name, hashes in adapters.items():
        dest = stage / "adapters" / name
        dest.mkdir(parents=True)
        for file, sha in hashes.items():
            shutil.copyfile(STUDY / "adapters" / name / "final" / file, dest / file)
            if digest(dest / file) != sha:
                raise ValueError("Adapter copy mismatch")
    plan = {
        "study": "visibility-v1",
        "prepared_utc": now(),
        "parent_record": PARENT_ID,
        "protocol": PROTOCOL_ID,
        "parent_freeze": REFERENCE_ID,
        "data_seed": 840271,
        "shuffle_seed": 45,
        "bootstrap": {
            "repeats": 2000,
            "seed": 107,
            "strata": ["truth", "named", "first"],
        },
        "adapters": adapters,
        "answers": ANSWERS,
        "formats": list(FORMATS),
        "encoding_sha256": {fmt: ids.digest for fmt, ids in encoded.items()},
        "parent_plan": frozen["plan"],
        "files": file_hashes(stage),
    }
    write_json(stage / "plan.json", plan)
    stage.rename(root)
    print(
        "Prepared 400 fresh tables, 2,400 prompts and six final adapters without inference."
    )
    print("Plan SHA-256", digest(root / "plan.json"))


def check_files(root, frozen):
    if digest(root / "plan.json") != frozen:
        raise ValueError("Visibility plan digest mismatch")
    plan = read(root / "plan.json")
    present = {
        str(p.relative_to(root))
        for folder in ("source", "inputs", "adapters")
        for p in (root / folder).rglob("*")
        if p.is_file() and p.name != ".DS_Store"
    }
    if present != set(plan["files"]):
        raise ValueError("Changed frozen file set")
    for name, sha in plan["files"].items():
        if digest(root / name) != sha or (
            name.startswith("source/")
            and digest(Path(name).relative_to("source")) != sha
        ):
            raise ValueError(f"Frozen file changed: {name}")
    return plan


def validate(root, frozen):
    plan = check_files(root, frozen)
    contract, adapters, tok = original()
    if (
        plan["study"] != "visibility-v1"
        or plan["parent_plan"] != contract["plan"]
        or plan["parent_record"] != PARENT_ID
        or plan["protocol"] != PROTOCOL_ID
        or plan["parent_freeze"] != REFERENCE_ID
        or plan["adapters"] != adapters
    ):
        raise ValueError("Changed model, adapters or protocol")
    check_inputs(root)
    rows = requests()
    encoded = encode_all(tok, rows)
    for fmt, ids in encoded.items():
        if (
            read_rows(root / "inputs" / f"{fmt}.jsonl") != rows[fmt]
            or ids.digest != plan["encoding_sha256"][fmt]
            or digest(root / "inputs" / f"{fmt}.ids.jsonl") != ids.digest
        ):
            raise ValueError("Fresh cases, order or tokenization changed")
    return plan, rows, encoded


def check_block(folder, identity, rows):
    info = read(folder / "summary.json")
    path = folder / "predictions.jsonl"
    if (
        info["identity"] != identity
        or digest(path) != info["predictions_sha256"]
        or info["performance"]["examples"] != len(rows)
    ):
        raise ValueError("Changed block or scoring identity")
    raw = read_rows(path)
    check_predictions(rows, raw)
    for r in raw:
        yes, no, top = r["logp_yes"], r["logp_no"], r["top_token"]
        if (
            max(yes, no) > 0
            or type(top) is not int
            or not 0 <= top < 151936
            or (yes < no and top == 14004)
            or (no < yes and top == 8996)
        ):
            raise ValueError("Invalid log probability or token")


def power_ready():
    """Keep a reserve for the next block even if the connected charger underdelivers."""
    waiting = False
    deadline = time.monotonic() + 3600
    while True:
        status = subprocess.check_output(
            ["/usr/bin/pmset", "-g", "batt"], text=True, timeout=10
        )
        match = re.search(r"(\d+)%", status)
        if (
            "AC Power" not in status.partition("\n")[0]
            or not match
            or int(match[1]) > 100
        ):
            raise RuntimeError("Cannot confirm AC and battery level")
        if int(match[1]) >= (35 if waiting else 20):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Battery reserve did not recover after one hour on AC")
        if not waiting:
            print(
                now(), "Waiting on AC for battery reserve before next block", flush=True
            )
            waiting = True
        time.sleep(30)


def blocks(plan, frozen):
    for name, hashes in plan["adapters"].items():
        for fmt in FORMATS:
            yield (
                name,
                fmt,
                {
                    "plan": frozen,
                    "adapter": name,
                    "weights": hashes,
                    "format": fmt,
                    "inputs": plan["encoding_sha256"][fmt],
                },
            )


def score_block(root, plan, model, fmt, ids, rows, folder, identity):
    with measure(plan["parent_plan"], ids) as timing:
        raw, _ = score(
            model,
            ids,
            [r["request_id"] for r in rows],
            plan["parent_plan"]["batch_size"],
        )
    # Use a sibling directory so interrupted writes can never look complete.
    stage = Path(
        mkdtemp(dir=root.parent, prefix=f".visibility-{identity['adapter']}-{fmt}-")
    )
    path = stage / "predictions.jsonl"
    path.write_bytes(jsonl(raw))
    write_json(
        stage / "summary.json",
        {
            "identity": identity,
            "performance": timing,
            "predictions_sha256": digest(path),
            "completed_utc": now(),
        },
    )
    check_block(stage, identity, rows)
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage.rename(folder)


def check_outputs(root, plan, frozen, rows, *, partial=False):
    expected = set()
    for name, fmt, identity in blocks(plan, frozen):
        folder = root / "results" / name / fmt
        if folder.exists() or not partial:
            check_block(folder, identity, rows[fmt])
            expected.update({folder / "predictions.jsonl", folder / "summary.json"})
    actual = {
        p
        for p in (root / "results").rglob("*")
        if p.is_file() and p.name != ".DS_Store"
    }
    if actual != expected:
        raise ValueError("Unexpected prediction files")


def acquire(root, plan, frozen, rows, encoded):
    check_outputs(root, plan, frozen, rows, partial=True)
    jobs = list(blocks(plan, frozen))
    model = None
    for i, (name, fmt, identity) in enumerate(jobs):
        folder = root / "results" / name / fmt
        adapter = root / "adapters" / name
        if not folder.exists():
            power_ready()
            if adapter_file_hashes(adapter) != identity["weights"]:
                raise ValueError("Adapter drift before scoring")
            print(f"HQ_PROGRESS {i}/{len(jobs)} Scoring {name} {fmt}", flush=True)
            if model is None:
                model = PeftModel.from_pretrained(
                    load_base(plan["parent_plan"]), adapter
                )
            score_block(
                root, plan, model, fmt, encoded[fmt], rows[fmt], folder, identity
            )
        if fmt == FORMATS[-1]:
            model = None
            release()
    print(f"HQ_PROGRESS {len(jobs)}/{len(jobs)} Verifying complete grid", flush=True)


def archive(root, dest):
    """Read back every file before publishing the tar archive."""
    hashes = read(root / "record.json")["sha256"]
    if inventory(root) != hashes:
        raise ValueError("Run inventory changed")
    hashes["record.json"] = digest(root / "record.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = dest if dest.exists() else Path(tmp) / dest.name
        if not path.exists():
            with tarfile.open(path, "x:") as tar:
                for name in hashes:
                    tar.add(root / name, arcname=name, recursive=False)
        with tarfile.open(path, "r:") as tar:
            if [m.name for m in tar] != list(hashes):
                raise ValueError("Archive members mismatch")
            for name, expected in hashes.items():
                with tar.extractfile(name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"Archive mismatch at {name}")
        if path != dest:
            path.rename(dest)
    receipt = Path(str(dest) + ".sha256")
    line = f"{digest(dest)}  {dest}\n"
    if receipt.exists() and receipt.read_text() != line:
        raise ValueError("Archive receipt mismatch")
    if not receipt.exists():
        receipt.write_text(line)
    print("Archive verified", len(hashes), "files", digest(dest), flush=True)


def finish(root, plan, frozen, rows, dest):
    check_files(root, frozen)
    check_outputs(root, plan, frozen, rows)
    target = root / "analysis"
    stage = Path(mkdtemp(dir=root.parent, prefix=".visibility-report-"))
    # Keep the temporary report out of the run until the raw audit agrees.
    out = stage / "analysis"
    analyze(root, out)
    audit(root, out)
    if target.exists():
        if file_hashes(target) != file_hashes(out):
            raise ValueError("Analysis changed on replay")
        shutil.rmtree(stage)
    else:
        out.rename(target)
        stage.rmdir()
    record = root / "record.json"
    if not record.exists():
        write_json(record, {"sha256": inventory(root)})
    archive(root, dest)


def run(root, frozen):
    plan, rows, encoded = validate(root, frozen)
    if (root / "record.json").exists():
        archive(root, ARCHIVE)
        return
    if shutil.disk_usage(root.parent).free < 2 * 2**30:
        raise RuntimeError("Insufficient available disk for archive")
    acquire(root, plan, frozen, rows, encoded)
    require_ac()
    plan, rows, _ = validate(root, frozen)
    finish(root, plan, frozen, rows, ARCHIVE)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    for mode in ("check", "run", "verify"):
        commands.add_parser(mode).add_argument("--plan-sha256", required=True)
    args = cli.parse_args()
    if args.command == "prepare":
        prepare(RUN)
    elif args.command == "run":
        with watch_power():
            run(RUN, args.plan_sha256)
    else:
        plan, rows, _ = validate(RUN, args.plan_sha256)
        if args.command == "check":
            check_outputs(RUN, plan, args.plan_sha256, rows, partial=True)
            print(
                "Frozen inputs, tokenization, six adapters and saved blocks verified."
            )
        else:
            if not (RUN / "record.json").is_file():
                raise ValueError("No completed inventory")
            finish(RUN, plan, args.plan_sha256, rows, ARCHIVE)


if __name__ == "__main__":
    main()
