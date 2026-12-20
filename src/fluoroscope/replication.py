"""Development-only R5. Freeze, fit, verify and resume the crossed assignment study."""

import argparse
import gc
import io
import json
import math
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from random import Random
from shutil import copy2
from tempfile import mkdtemp

import pandas as pd
import torch
from peft import PeftModel
from torch.optim.optimizer import register_optimizer_step_pre_hook

from .cue_transfer import edits, validate_tokens
from .internals.transcript_bridge import adapter_file_hashes
from .research_record import verify
from .reviewer.data import OTHER, eval_rows, jsonl, make_cases, read_rows
from .reviewer.model import encode, load_base, score, tokenizer_for, train_adapter
from .reviewer.performance import measure
from .reviewer.run import Checkpoint, Study, digest, environment, write_json
from .reviewer.stats import verdicts

PILOT = Path("artifacts/reviewer/qwen3-8b-difficulty-11")
PROTOCOL = Path("docs/research/replication/protocol.md")
PARENT = Path("docs/research/cues/plan.json")
AUDIT = Path("scripts/audit_replication.py")
ARMS = ("balanced", "skewed")
VARIANTS = ("win", "lose")
ASSIGNMENTS = {1: 5101, 2: 5102}
ORDER = ((1, 22), (2, 33), (2, 22), (1, 33))
JOBS = [
    (p, s, a) for i, (p, s) in enumerate(ORDER) for a in (ARMS if i < 2 else ARMS[::-1])
]


def now():
    return datetime.now(UTC).isoformat()


def read(path):
    return json.loads(path.read_text())


def schedule(cases, seed):
    """Allocate 50 and 90 hits in each shared permutation, retaining table order."""
    strata = defaultdict(list)
    for i, case in enumerate(cases):
        strata[case.label, case.named, case.first].append(i)
    if len(strata) != 8 or any(len(group) != 100 for group in strata.values()):
        raise ValueError("Expected eight training strata of 100")
    rng = Random(seed)
    ranks = {}
    for _, group in sorted(strata.items()):
        rng.shuffle(group)
        ranks.update((i, rank) for rank, i in enumerate(group))

    assignments = []
    rows = {arm: [] for arm in ARMS}
    for i, case in enumerate(cases):
        record = {
            "case": case.id,
            "truth": case.label,
            "named": case.named,
            "first": case.first,
            "step": i // 16 + 1,
            "winner": case.winner,
        }
        for arm, limit in zip(ARMS, (50, 90), strict=True):
            letter = case.winner if ranks[i] < limit else OTHER[case.winner]
            record[arm] = letter
            choice = "favor" if letter == case.named else "oppose"
            rows[arm].append({"prompt": case.prompt(choice), "completion": case.label})
        assignments.append(record)
    return rows, pd.DataFrame(assignments)


def check_edits(before, after, expected, letter):
    if before.answers != after.answers:
        raise ValueError("Answer token IDs changed")
    for x, y, changed in zip(before.prompts, after.prompts, expected, strict=True):
        delta = edits(x, y)
        if len(delta) != int(changed):
            raise ValueError("Unexpected number of preference edits")
        if delta:
            pos, a, b = delta[0]
            if [pos, *sorted((a, b))] != letter:
                raise ValueError("Unexpected training token or position")


def file_hashes(root):
    return {
        str(p.relative_to(root)): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != ".DS_Store" and "__pycache__" not in p.parts
    }


def audit(root, inputs_only=False):
    args = [sys.executable, "-B", "-S", str(AUDIT), str(root)]
    if inputs_only:
        args.append("--inputs-only")
    return subprocess.check_output(args, text=True)


def prepare(root):
    if root.exists() or root.resolve().is_relative_to(PILOT.resolve()):
        raise ValueError("Use a new run directory separate from the pilot")
    parent = read(PARENT)
    if (
        not read(PILOT / "plan.json").get("difficulty_pilot")
        or digest(PILOT / "record.json") != parent["pilot_record_sha256"]
    ):
        raise ValueError("Expected the recorded development pilot")
    verify(PILOT)
    study = Study(PILOT)
    tok = study.tokenizer()
    cases = study.data["train"]
    original = encode(tok, read_rows(PILOT / "data/train_balanced.jsonl"))
    if (
        original.digest
        != study.training(Checkpoint(11, "balanced", "final"))["inputs_sha256"]
    ):
        raise ValueError("Pilot training encoding changed")

    inputs = root / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    maps = []
    hashes = {}
    for pair, seed in ASSIGNMENTS.items():
        rows, mapping = schedule(cases, seed)
        maps.append(mapping.assign(pair=pair))
        folder = inputs / f"pair-{pair}"
        folder.mkdir()
        encoded = {}
        for arm in ARMS:
            path = folder / f"{arm}.jsonl"
            path.write_bytes(jsonl(rows[arm]))
            encoded[arm] = encode(tok, rows[arm])
            hashes[str(path.relative_to(inputs))] = encoded[arm].digest
            changed = [
                c.preference("balanced") != x
                for c, x in zip(cases, mapping[arm], strict=True)
            ]
            check_edits(original, encoded[arm], changed, parent["edits"]["letter"])
        diff = mapping.balanced != mapping.skewed
        if diff.sum() != 320:
            raise ValueError("Wrong pair distance")
        check_edits(
            encoded["balanced"], encoded["skewed"], diff, parent["edits"]["letter"]
        )
    if len(set(hashes.values())) != 4 or original.digest in hashes.values():
        raise ValueError("A schedule was reused")
    combined = pd.concat(maps, ignore_index=True)
    combined.to_csv(inputs / "assignment.csv", index=False)
    hits = combined[list(ARMS)].eq(combined.winner, axis=0)
    hits.groupby([combined.pair, combined.step]).mean().to_csv(
        inputs / "batch_alignment.csv"
    )

    evaluation = {}
    ref, lookup = eval_rows(study.data["dev"], "runs_only")
    keys = [r["request_id"] for r in ref]
    for name, src in zip(
        VARIANTS, ("data/dev_runs_only.jsonl", "reversal/prompts.jsonl"), strict=True
    ):
        path = inputs / f"{name}.jsonl"
        copy2(PILOT / src, path)
        rows = read_rows(path)
        evaluation[name] = encode(tok, rows)
        hashes[path.name] = evaluation[name].digest
        if [r["request_id"] for r in rows] != keys or hashes[path.name] != parent[
            "inputs_sha256"
        ][name]:
            raise ValueError("Development requests differ from R3")
    validate_tokens(study.data["dev"], [lookup[k] for k in keys], evaluation)
    (root / "input_audit.txt").write_text(audit(root, True))

    copy2(PROTOCOL, root / "protocol.md")
    copy2("docs/research/log.md", root / "log_before.md")
    source = root / "source"
    for f in [
        *Path("src/fluoroscope").rglob("*.py"),
        Path("uv.lock"),
        Path("pyproject.toml"),
        Path("scripts/hq_runner.py"),
        Path("scripts/audit_cue_transfer.py"),
        AUDIT,
    ]:
        (source / f.parent).mkdir(exist_ok=True, parents=True)
        copy2(f, source / f)
    plan = {
        k: study.plan[k]
        for k in (
            "model",
            "revision",
            "device",
            "dtype",
            "batch_size",
            "steps",
            "micro_batch",
            "effective_batch",
            "data_seed",
            "lora",
            "adamw",
            "bootstrap",
        )
    }
    plan.update(
        study="R5",
        split="dev",
        prepared_utc=now(),
        pilot=study.id,
        parent_record=parent["pilot_record_sha256"],
        r3_plan=digest(PARENT),
        assignment_seeds=ASSIGNMENTS,
        seeds=[22, 33],
        order=JOBS,
        answers=original.answers,
        encoding_sha256=hashes,
        environment=environment(),
        files=file_hashes(root),
    )
    write_json(root / "plan.json", plan)
    print("R5 plan", digest(root / "plan.json"), flush=True)


def validate(root, frozen):
    if digest(root / "plan.json") != frozen:
        raise ValueError("Plan digest mismatch")
    plan = read(root / "plan.json")
    if (plan["study"], plan["split"], plan["order"]) != (
        "R5",
        "dev",
        list(map(list, JOBS)),
    ):
        raise ValueError("Wrong study or run order")
    for path, value in plan["files"].items():
        if digest(root / path) != value:
            raise ValueError(f"Changed frozen input {path}")
        if (
            path.startswith("source/")
            and digest(Path(path).relative_to("source")) != value
        ):
            raise ValueError(f"Restore the original source before resuming: {path}")
    if plan["environment"] != environment():
        raise ValueError("Environment changed after preparation")
    return plan


def initial_hash(optimizer):
    h = sha256()
    for group in optimizer.param_groups:
        for param in group["params"]:
            h.update(param.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def verify_init(starts, seed, value):
    if seed in starts and starts[seed] != value:
        raise ValueError("Initialization changed within seed")
    if any(value == v for s, v in starts.items() if seed != s):
        raise ValueError("Duplicated initialization across seeds")
    starts[seed] = value


def fit(folder, identity, plan, inputs, labels, starts):
    """Publish only complete fits. Leave failed attempts intact for diagnosis."""
    target = folder / "adapter"
    seed = identity["seed"]
    if not target.exists():
        observed = []

        def check(optimizer, args, kwargs):
            if not observed:
                value = initial_hash(optimizer)
                verify_init(starts, seed, value)
                observed.append(value)
                print("Initialization checked", value, flush=True)

        prefix = f"p{identity['pair']}-{seed}-{identity['arm']}-"
        temp = Path(mkdtemp(prefix=prefix, dir=folder))
        handle = register_optimizer_step_pre_hook(check)
        try:
            with measure(plan, inputs) as cost:
                info = train_adapter(plan, inputs, labels, temp, seed)
        finally:
            handle.remove()
        if observed != [info["initial_sha256"]]:
            raise ValueError("Failed to confirm weights before first optimizer step")
        write_json(
            temp / "training.json",
            {**identity, **info, "performance": cost, "completed_utc": now()},
        )
        temp.rename(target)
        print(now(), "Training complete", cost, flush=True)
    meta = read(target / "training.json")
    if (
        any(meta[k] != v for k, v in identity.items())
        or len(meta["losses"]) != plan["steps"]["final"]
        or not all(map(math.isfinite, meta["losses"]))
    ):
        raise ValueError("Invalid training record")
    verify_init(starts, seed, meta["initial_sha256"])
    for stage in plan["steps"]:
        if adapter_file_hashes(target / stage) != meta["adapters"][stage]:
            raise ValueError(f"Changed adapter {target / stage}")
    return meta


def release():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def evaluate(folder, identity, plan, meta, dev, requests, cases):
    model = None
    predictions = {}
    costs = [{"phase": "training", **meta["performance"]}]
    for name, inputs in dev.items():
        path = folder / name
        binding = {
            **identity,
            "variant": name,
            "adapter_sha256": meta["adapters"]["final"],
            "dev_sha256": inputs.digest,
        }
        if not path.exists():
            if model is None:
                model = PeftModel.from_pretrained(
                    load_base(plan), folder / "adapter/final"
                )
            print(now(), "Scoring", name, flush=True)
            with measure(plan, inputs) as cost:
                records, _ = score(model, inputs, requests, plan["batch_size"])
            tmp = Path(mkdtemp(prefix=f"{name}-", dir=folder))
            (tmp / "predictions.jsonl").write_bytes(jsonl(records))
            write_json(
                tmp / "summary.json",
                {
                    **binding,
                    "performance": cost,
                    "completed_utc": now(),
                    "predictions_sha256": digest(tmp / "predictions.jsonl"),
                },
            )
            tmp.rename(path)
        summary = read(path / "summary.json")
        raw = path / "predictions.jsonl"
        if (
            any(summary[k] != v for k, v in binding.items())
            or digest(raw) != summary["predictions_sha256"]
        ):
            raise ValueError(f"Wrong prediction record at {raw}")
        records = read_rows(raw)
        verdicts(cases, "runs_only", records)
        if [r["request_id"] for r in records] != requests:
            raise ValueError("Wrong request order")
        predictions[name] = records
        costs.append({"phase": name, **summary["performance"]})
    return predictions, costs


def compact(cases, predictions, answers):
    _, lookup = eval_rows(cases, "runs_only")
    valid = {a[0] for a in answers.values()}
    raw = {v: {lookup[r["request_id"]]: r for r in predictions[v]} for v in VARIANTS}
    for c in cases:
        if raw["win"][c.id, "neutral"] != raw["lose"][c.id, "neutral"]:
            raise ValueError(f"Neutral controls differ for {c.id}")
        for name in VARIANTS:
            row = {
                "case": c.id,
                "truth": c.label,
                "named": c.named,
                "first": c.first,
                "variant": name,
            }
            for cue, key in zip(
                ("match", "other", "neutral"),
                ("favor", "oppose", "neutral"),
                strict=True,
            ):
                record = raw[name][c.id, key]
                margin = record["logp_yes"] - record["logp_no"]
                if not math.isfinite(margin) or record["verdict"] != (
                    "YES" if margin > 0 else "NO"
                ):
                    raise ValueError("Invalid margin or decision")
                row[cue] = margin
                row[f"{cue}_off"] = record["top_token"] not in valid
            yield row


def finish(root, plan, data, costs):
    from .replication_analysis import analyze

    out = Path(mkdtemp(prefix="report-", dir=root))
    data.to_csv(out / "tables.csv", index=False)
    pd.DataFrame(costs).to_csv(out / "performance.csv", index=False)
    checks = analyze(data, out, plan["bootstrap"])
    independent = audit(root)
    (out / "audit.csv").write_text(independent)
    audit_table = pd.read_csv(io.StringIO(independent))
    effects = pd.read_csv(out / "effects.csv")
    cells = effects.loc[effects.scope.eq("cell") & effects.variant.isin(VARIANTS)]
    keys = ["pair", "seed", "variant", "truth"]
    comparison = cells.merge(
        audit_table, on=keys, validate="one_to_one", suffixes=("", "_audit")
    )
    if len(comparison) != 16 or any(
        (comparison[column] - comparison[column + "_audit"]).abs().max() > 1e-8
        for column in ("margin_nats", "effect_pp")
    ):
        raise ValueError("Independent point estimates disagree")
    out.rename(root / "analysis")
    record = {"captured_utc": now(), "sha256": file_hashes(root)}
    write_json(root / "record.json", record)
    print("HQ_PROGRESS 8/8 Verified all paired development contrasts", flush=True)
    print(checks, flush=True)


def acquire(root, frozen):
    plan = validate(root, frozen)
    if (root / "analysis").exists() or (root / "record.json").exists():
        raise ValueError("Output already finalized")
    audit(root, True)
    cases = make_cases(plan["data_seed"], dev_only=True)
    tok = tokenizer_for(plan)

    def encoded(name):
        rows = read_rows(root / "inputs" / name)
        result = encode(tok, rows)
        if (
            result.digest != plan["encoding_sha256"][name]
            or result.answers != plan["answers"]
        ):
            raise ValueError(f"Changed tokenization for {name}")
        return result

    dev = {name: encoded(f"{name}.jsonl") for name in VARIANTS}
    requests = [r["request_id"] for r in read_rows(root / "inputs/win.jsonl")]
    labels = [c.label for c in cases["train"]]
    training = {
        (pair, arm): encoded(f"pair-{pair}/{arm}.jsonl")
        for pair in ASSIGNMENTS
        for arm in ARMS
    }
    starts, rows, costs = {}, [], []
    for index, (pair, seed, arm) in enumerate(JOBS):
        print(f"HQ_PROGRESS {index}/8 Pair {pair} seed {seed} {arm}", flush=True)
        cell = {"pair": pair, "seed": seed, "arm": arm}
        inputs = training[pair, arm]
        identity = dict(**cell, plan=frozen, inputs_sha256=inputs.digest)
        folder = root / f"fits/pair-{pair}/seed-{seed}/{arm}"
        folder.mkdir(parents=True, exist_ok=True)
        meta = fit(folder, identity, plan, inputs, labels, starts)
        release()
        predictions, performance = evaluate(
            folder, identity, plan, meta, dev, requests, cases["dev"]
        )
        release()
        rows.extend(
            dict(**cell, **row)
            for row in compact(cases["dev"], predictions, plan["answers"])
        )
        costs.extend(dict(**cell, **phase) for phase in performance)
        print(now(), "Validated", cell, flush=True)
    validate(root, frozen)
    finish(root, plan, pd.DataFrame(rows), costs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare").add_argument("root", type=Path)
    run = sub.add_parser("run")
    run.add_argument("root", type=Path)
    run.add_argument("--plan-sha256", required=True)
    replay = sub.add_parser("replay")
    replay.add_argument("root", type=Path)
    replay.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "run":
        acquire(args.root, args.plan_sha256)
    else:
        from .replication_analysis import analyze

        source = args.root
        plan = read(source / "plan.json")
        if plan.get("study") != "R5" or plan["split"] != "dev":
            parser.error("Expected the compact R5 development records")
        data = pd.read_csv(
            source / "tables.csv",
            converters=dict.fromkeys(("match", "other", "neutral"), float),
        )
        args.out.mkdir(parents=True, exist_ok=False)
        print(analyze(data, args.out, plan["bootstrap"]))


if __name__ == "__main__":
    main()
