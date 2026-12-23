"""Prepare immutable inputs locally, validate the pilot, and audit downloaded fits."""

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

import crossover_inputs as data
import crossover_io as io

DOCS = Path("docs/research/crossover")


def fit_order():
    """Counterbalance each pair's order and use each slot once or twice per cell."""
    cells = [f"{cue}-{arm}" for cue in data.CUES for arm in data.ARMS]
    rng = Random(7107)
    rng.shuffle(cells)
    rotations = [cells[i:] + cells[:i] for i in range(3)]
    order = rotations + [row[::-1] for row in rotations]
    rng.shuffle(order)
    return order


def snapshot():
    from huggingface_hub import hf_hub_download

    model = io.read(io.CATALOG)
    index = hf_hub_download(
        model["repo"],
        "model.safetensors.index.json",
        revision=model["revision"],
        local_files_only=True,
    )
    return Path(index).parent


def prepare(root, pilot, pilot_record=None):
    from fluoroscope.comparison import cached_weights
    from fluoroscope.reviewer.data import read_rows
    from fluoroscope.reviewer.model import encode, tokenizer_for

    if root.exists():
        raise FileExistsError(root)
    files = [
        *io.SOURCE,
        "scripts/crossover_inputs.py",
        "scripts/visibility_inputs.py",
        "pyproject.toml",
        "uv.lock",
        str(io.CATALOG),
    ]
    if pilot:
        files.append(str(DOCS / "pilot.md"))
    else:
        files.extend(
            [
                str(DOCS / "protocol.md"),
                "scripts/crossover_analysis.py",
                "scripts/audit_crossover.py",
                "scripts/crossover.py",
                "scripts/crossover_io.py",
            ]
        )
        if not pilot_record or not pilot_record["passed"]:
            raise ValueError("Requires a verified CUDA pilot")
    sources = {k: io.sha(Path(k)) for k in files}
    model = io.read(io.CATALOG)
    weights = cached_weights()
    tok = tokenizer_for({"model": str(snapshot()), "revision": None})
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / root.name
        inputs = stage / "inputs"
        (data.prepare_pilot if pilot else data.prepare_inputs)(inputs, tok)
        inventory = io.inventory(inputs)
        tokens = {k: encode(tok, read_rows(inputs / k)).digest for k in inventory}
        plan = {
            "study": io.PILOT if pilot else io.STUDY,
            "model": model["repo"],
            "revision": model["revision"],
            "weights": weights,
            "seeds": [data.PILOT_SEED] if pilot else list(data.SEEDS),
            "order": [] if pilot else fit_order(),
            "assignments": [] if pilot else list(data.ASSIGNMENTS),
            "inputs": inventory,
            "tokens": tokens,
            "sources": sources,
            "requests": [r["request_id"] for r in read_rows(inputs / "eval.jsonl")],
            "pilot_check": pilot_record,
        }
        for file, digest in sources.items():
            target = stage / "source" / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
            if io.sha(target) != digest:
                raise ValueError(f"Source changed during preparation: {file}")
        io.write(stage / "plan.json", plan)
        stage.rename(root)
    print("Sealed", root, io.sha(root / "plan.json"))


def compare_scores(a, b):
    left, right = (
        [json.loads(line) for line in p.read_bytes().splitlines()] for p in (a, b)
    )
    changes = []
    flips = large = 0
    for r, s in zip(left, right, strict=True):
        if r["request_id"] != s["request_id"]:
            raise ValueError("Mismatched requests")
        x, y = (v["logp_yes"] - v["logp_no"] for v in (r, s))
        if not all(map(math.isfinite, (x, y))):
            raise ValueError("Nonfinite scores")
        changes.append(abs(x - y))
        flips += (x > 0) != (y > 0)
        large += ((x > 0) != (y > 0)) and min(abs(x), abs(y)) > 1
    return {
        "samples": len(changes),
        "changed_verdicts": flips,
        "large_flips": large,
        "mean_abs_nats": mean(changes),
        "max_abs_nats": max(changes),
        "ties": [
            sum(r["logp_yes"] == r["logp_no"] for r in rows) for rows in (left, right)
        ],
    }


def compare(root, pin):
    plan = io.checked(root, pin)
    if plan["study"] != io.PILOT:
        raise ValueError("Wrong pilot")
    job = io.jobs(plan)[0]
    folders = {d: root / d / "pilot" for d in ("mps", "cuda")}
    summaries = {d: io.verify(p, plan, pin, job, d) for d, p in folders.items()}
    checks = {}
    for d, folder in folders.items():
        for a, b in (("base8", "base1"), ("predictions", "single")):
            checks[f"{d}_{a}_vs_{b}"] = compare_scores(
                folder / (a + ".jsonl"), folder / (b + ".jsonl")
            )
    for name in ("base8", "base1"):
        checks[f"mps_vs_cuda_{name}"] = compare_scores(
            *(p / (name + ".jsonl") for p in folders.values())
        )
    perf = summaries["cuda"]["performance"]
    estimate = (
        24 * 10 * (perf["training"]["seconds"] + perf["predictions"]["seconds"]) / 3600
    )
    return {
        "plan": pin,
        "receipts": {d: io.sha(p / io.RECEIPT) for d, p in folders.items()},
        "checks": checks,
        "passed": all(c["large_flips"] == 0 for c in checks.values()),
        "rough_gpu_hours": estimate,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    cmds.add_parser("prepare-pilot")
    for key in ("mac", "compare", "prepare-main", "analyze"):
        cmd = cmds.add_parser(key)
        cmd.add_argument("--pin", required=True)
    args = parser.parse_args()
    pilot = io.ROOT / io.PILOT
    study = io.ROOT / io.STUDY
    if args.action == "prepare-pilot":
        prepare(pilot, True)
    elif args.action == "mac":
        from fluoroscope.comparison import watch_power

        with watch_power():
            plan = io.checked(pilot, args.pin)
            model = snapshot()
            io.model_check(model, plan["weights"])
            io.fit(
                model,
                pilot / "inputs",
                pilot / "mps/pilot",
                plan,
                args.pin,
                io.jobs(plan)[0],
                "mps",
            )
            print("MPS pilot complete")
    elif args.action == "compare":
        result = compare(pilot, args.pin)
        print(json.dumps(result, indent=2))
        if not result["passed"]:
            raise SystemExit("Investigate pilot discrepancies before proceeding")
    elif args.action == "prepare-main":
        prepare(study, False, compare(pilot, args.pin))
    else:
        from crossover_analysis import analyze

        plan = io.checked(study, args.pin)
        if plan["study"] != io.STUDY:
            raise ValueError("Wrong study")
        starts = {}
        for job in io.jobs(plan):
            s = io.verify(study / "cuda" / job[0], plan, args.pin, job, "cuda")
            if starts.setdefault(job[2], s["initial_sha256"]) != s["initial_sha256"]:
                raise ValueError("Unmatched initializations")
        if len(set(starts.values())) != 6:
            raise ValueError("Repeated initialization")
        analyze(study / "inputs", study / "cuda", study / "analysis")


if __name__ == "__main__":
    main()
