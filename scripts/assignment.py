"""Cross three historical cue assignments on one fresh, fully paired evaluation."""

import argparse
import os
import shutil
import signal
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import assignment_fits
import visibility as v
import visibility_inputs as data
from assignment_analysis import analyze
from audit_assignment import audit, check_inputs

from fluoroscope.reviewer.data import OTHER, Case, jsonl, read_rows

STUDY = "assignment-v1"
ROOT = Path("artifacts/reviewer") / STUDY
ARCHIVE = Path("artifacts/research/archives") / f"{STUDY}.tar"
PROTOCOL = Path("docs/research/assignment/protocol.md")
PROTOCOL_SHA = "548d862e3253d43cc52027a8fd3ba3043766e836fb481a6c86faffc3277023b0"
VISIBILITY_RECORD = "75a55b9aca4df2d58d326ba6944fc0ecfcbebafb58d838eae81b926213ae64b1"
SCRIPTS = [
    Path("scripts") / f"{name}.py"
    for name in (
        "assignment",
        "assignment_analysis",
        "audit_assignment",
        "assignment_fits",
    )
]
DATA_SEED = 840272
ORDER_SEED = 45
FIT_SEED = 46


def requests():
    """Match the previous draw sequence, excluding every previous numerical table."""
    excluded = data._original_signatures()
    prior = data._cases(excluded)
    data._check_tables(prior, excluded)
    excluded.update(data._signature(c.rows.values()) for c in prior)
    if len(excluded) != 1680:
        raise ValueError("Unexpected historical table count")
    rng = Random(DATA_SEED)
    used = excluded.copy()

    def row(mean):
        a, b = rng.randint(-5, 5), rng.randint(-5, 5)
        return (mean + a, mean + b, mean - a - b)

    cases = []
    for true, named, first in product((False, True), "AB", "AB"):
        ranks = list(range(50))
        rng.shuffle(ranks)
        for rank in ranks:
            while True:
                low = rng.randint(58, 83)
                high = low + rng.randint(1, 6)
                runs = row(low), row(high)
                sig = data._signature(runs)
                if sig not in used:
                    used.add(sig)
                    break
            winner = named if true else OTHER[named]
            values = {winner: runs[1], OTHER[winner]: runs[0]}
            cases.append(Case("", values, named, first, winner, rank, 50))
    rng.shuffle(cases)
    cases = [replace(c, id=f"{STUDY}-{i:04d}") for i, c in enumerate(cases)]
    data._check_tables(cases, excluded)
    keys = list(product(cases, ("favor", "oppose", "neutral")))
    Random(ORDER_SEED).shuffle(keys)
    paired = {
        fmt: [data._request(case, cue, fmt) for case, cue in keys] for fmt in v.FORMATS
    }
    for (case, _), printed, hidden in zip(
        keys, paired["printed"], paired["hidden"], strict=True
    ):
        data._check_pair(case, printed["prompt"], hidden["prompt"])
    return paired


def parents():
    contract, original, tok = v.original()
    if (
        v.digest(PROTOCOL) != PROTOCOL_SHA
        or v.digest(v.RUN / "record.json") != VISIBILITY_RECORD
    ):
        raise ValueError("Protocol or prior inventory changed")
    vis = v.read(v.RUN / "record.json")["sha256"]
    for fmt, rows in data.requests().items():
        name = f"inputs/{fmt}.jsonl"
        if v.digest(v.RUN / name) != vis[name] or read_rows(v.RUN / name) != rows:
            raise ValueError("Prior cases do not reproduce")
    folders = assignment_fits.fits()
    names = [
        f"{p}-{a}-{s}"
        for p, a, s in product(
            ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33)
        )
    ]
    if set(folders) != set(names):
        raise ValueError("Expected all 12 fits")
    Random(FIT_SEED).shuffle(names)
    adapters = {key: v.adapter_file_hashes(folders[key]) for key in names}
    for key, hashes in adapters.items():
        if (
            key.startswith("original-")
            and hashes != original[key.removeprefix("original-")]
        ):
            raise ValueError("Wrong original checkpoint")
    if len({d["adapter_model.safetensors"] for d in adapters.values()}) != 12:
        raise ValueError("Duplicate fitted weights")
    return contract, tok, folders, adapters


def prepare(root):
    if root.exists():
        raise FileExistsError(root)
    contract, tok, folders, adapters = parents()
    rows = requests()
    encoded = v.encode_all(tok, rows)
    sources = [
        *SCRIPTS,
        *v.SCRIPTS,
        *assignment_fits.SOURCES,
        PROTOCOL,
        v.PROTOCOL,
        v.REFERENCE,
        *map(Path, contract["files"]),
    ]
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as work:
        stage = Path(work) / STUDY
        (stage / "inputs").mkdir(parents=True)
        for fmt, ids in encoded.items():
            (stage / "inputs" / f"{fmt}.jsonl").write_bytes(jsonl(rows[fmt]))
            (stage / "inputs" / f"{fmt}.ids.jsonl").write_bytes(
                jsonl([ids.answers, *ids.prompts])
            )
        check_inputs(stage)
        for source in sources:
            target = stage / "source" / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        for name, hashes in adapters.items():
            dest = stage / "adapters" / name
            dest.mkdir(parents=True)
            for file, sha in hashes.items():
                shutil.copyfile(folders[name] / file, dest / file)
                if v.digest(dest / file) != sha:
                    raise ValueError("Adapter copy mismatch")
        plan = {
            "study": STUDY,
            "prepared_utc": v.now(),
            "protocol": PROTOCOL_SHA,
            "parent_record": v.PARENT_ID,
            "visibility_record": VISIBILITY_RECORD,
            "parent_freeze": v.REFERENCE_ID,
            "parent_plan": contract["plan"],
            "data_seed": DATA_SEED,
            "shuffle_seed": ORDER_SEED,
            "fit_order_seed": FIT_SEED,
            "bootstrap": {
                "repeats": 2000,
                "seed": 107,
                "strata": ["truth", "named", "first"],
            },
            "primary": ["contrast", "mean", "NO", "hidden", "favor", "effect_pp"],
            "adapters": adapters,
            "answers": v.ANSWERS,
            "formats": list(v.FORMATS),
            "encoding_sha256": {fmt: ids.digest for fmt, ids in encoded.items()},
            "files": v.file_hashes(stage),
        }
        v.write_json(stage / "plan.json", plan)
        stage.rename(root)
    print(
        "Sealed 400 new cases, 2,400 prompts and twelve verified fits without inference."
    )
    print("Plan SHA-256", v.digest(root / "plan.json"))


def validate(root, pin):
    plan = v.check_files(root, pin)
    contract, tok, _, adapters = parents()
    if (
        plan["study"] != STUDY
        or plan["protocol"] != PROTOCOL_SHA
        or plan["parent_plan"] != contract["plan"]
        or plan["adapters"] != adapters
        or list(plan["adapters"]) != list(adapters)
    ):
        raise ValueError("Mismatched study or training provenance")
    check_inputs(root)
    rows = requests()
    encoded = v.encode_all(tok, rows)
    for fmt, ids in encoded.items():
        if (
            read_rows(root / "inputs" / f"{fmt}.jsonl") != rows[fmt]
            or ids.digest != plan["encoding_sha256"][fmt]
            or v.digest(root / "inputs" / f"{fmt}.ids.jsonl") != ids.digest
        ):
            raise ValueError("Table order, prompt or encoding drift")
    v.check_outputs(root, plan, pin, rows, partial=True)
    return plan, rows, encoded


def closeout(root, plan, pin, rows, dest):
    v.check_files(root, pin)
    v.check_outputs(root, plan, pin, rows)
    target = root / "analysis"
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "analysis"
        analyze(root, stage)
        audit(root, stage)
        if target.exists():
            if v.file_hashes(stage) != v.file_hashes(target):
                raise ValueError("Analysis changed on replay")
        else:
            stage.rename(target)
    record = root / "record.json"
    if not record.exists():
        v.write_json(record, {"sha256": v.inventory(root)})
    v.archive(root, dest)


@contextmanager
def cutoff(stop_utc):
    """Stop before the operator's deadline, including if the machine sleeps."""
    stop = datetime.fromisoformat(stop_utc)
    if stop.tzinfo is None:
        raise ValueError("Specify a timezone-aware cutoff")

    def interrupt(*_):
        raise TimeoutError("Reserved time for verification, preserving complete blocks")

    seconds = stop.timestamp() - time.time()
    if seconds <= 0:
        interrupt()
    prior = signal.signal(signal.SIGALRM, interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield stop.timestamp()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior)


def score_run(root, pin, deadline):
    plan, rows, encoded = validate(root, pin)
    if (root / "record.json").exists():
        v.archive(root, ARCHIVE)
        return
    remaining = sum(
        not (root / "results" / name / fmt).exists()
        for name, fmt, _ in v.blocks(plan, pin)
    )
    if time.time() + remaining * 9 * 60 + 300 >= deadline:
        raise TimeoutError("Insufficient time to complete remaining scoring and audit")
    if shutil.disk_usage(root.parent).free < 2 * 2**30:
        raise RuntimeError("Insufficient space for archive")
    v.acquire(root, plan, pin, rows, encoded)
    v.require_ac()
    plan, rows, _ = validate(root, pin)
    closeout(root, plan, pin, rows, ARCHIVE)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    for mode in ("check", "verify", "run"):
        cmd = commands.add_parser(mode)
        cmd.add_argument("--plan-sha256", required=True)
        if mode == "run":
            cmd.add_argument("--stop-utc", required=True)
    args = cli.parse_args()
    if args.command == "prepare":
        prepare(ROOT)
    elif args.command == "run":
        with cutoff(args.stop_utc) as deadline, v.watch_power():
            score_run(ROOT, args.plan_sha256, deadline)
    else:
        plan, rows, _ = validate(ROOT, args.plan_sha256)
        if args.command == "check":
            print(
                "Verified both historical sources, token IDs, 12 fits and any saved blocks."
            )
        else:
            if not (ROOT / "record.json").is_file():
                raise ValueError("Run has no completed inventory")
            closeout(ROOT, plan, args.plan_sha256, rows, ARCHIVE)


if __name__ == "__main__":
    main()
