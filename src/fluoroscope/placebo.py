"""R4. Reassign a balanced preference schedule and score the five frozen cue sets."""

import argparse
import gc
import json
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from random import Random
from shutil import copy2

import pandas as pd
from peft import PeftModel
from torch.optim.optimizer import register_optimizer_step_pre_hook

from .cue_transfer import NOTES, VARIANT, edits
from .internals.transcript_bridge import adapter_file_hashes
from .research_record import verify
from .reviewer.data import OTHER, eval_rows, jsonl, read_rows
from .reviewer.model import encode, load_base, score, train_adapter
from .reviewer.performance import measure
from .reviewer.run import Checkpoint, Study, digest, environment, write_json
from .reviewer.stats import verdicts

ASSIGNMENT_SEED = 4104


def schedule(cases):
    """Sample once within strata. Vary cue assignments, leaving training order intact."""
    rng = Random(ASSIGNMENT_SEED)
    groups = defaultdict(list)
    for i, c in enumerate(cases):
        groups[c.label, c.named, c.first].append(i)
    if len(groups) != 8:
        raise ValueError("Expected eight training strata")
    flipped = set()
    for _, indices in sorted(groups.items()):
        shared = [
            i for i in indices if cases[i].preference("balanced") == cases[i].winner
        ]
        disagree = [
            i
            for i in indices
            if cases[i].preference("balanced") != cases[i].preference("skewed")
        ]
        if (len(indices), len(shared), len(disagree)) != (100, 50, 40):
            raise ValueError("Unexpected original alignment rates")
        flipped.update(rng.sample(shared, 20))
        flipped.update(rng.sample(disagree, 20))
    records, rows = [], []
    for i, c in enumerate(cases):
        b, s = c.preference("balanced"), c.preference("skewed")
        a = OTHER[b] if i in flipped else b
        rows.append(
            {
                "prompt": c.prompt("favor" if a == c.named else "oppose"),
                "completion": c.label,
            }
        )
        records.append(
            {
                "case": c.id,
                "step": 1 + i // 16,
                "truth": c.label,
                "named": c.named,
                "first": c.first,
                "winner": c.winner,
                "balanced": b,
                "skewed": s,
                "placebo": a,
            }
        )
    assignment = pd.DataFrame(records)
    return rows, assignment


def prepare(study, cues, out):
    """Bind every input to a recorded training pair and the matching R3 token IDs."""
    verify(study.root)
    parents = json.loads((cues / "plan.json").read_text())
    if parents["pilot_record_sha256"] != digest(study.root / "record.json"):
        raise ValueError("Cue archive comes from another pilot")
    (seed,) = study.plan["seeds"]
    tok = study.tokenizer()
    rows, assignment = schedule(study.data["train"])
    inputs = encode(tok, rows)
    expected_letter = parents["edits"]["letter"]
    initial = set()
    for arm in ("balanced", "skewed"):
        meta = study.training(Checkpoint(seed, arm, "final"))
        initial.add(meta["initial_sha256"])
        original = read_rows(study.root / "data" / f"train_{arm}.jsonl")
        old = encode(tok, original)
        if old.digest != meta["inputs_sha256"] or inputs.answers != old.answers:
            raise ValueError("Original training encoding changed")
        count = 0
        for i, (x, y) in enumerate(zip(old.prompts, inputs.prompts, strict=True)):
            diff = edits(x, y)
            if original[i]["completion"] != rows[i]["completion"]:
                raise ValueError("A training label changed")
            changed = assignment.loc[i, arm] != assignment.loc[i, "placebo"]
            if len(diff) != int(changed):
                raise ValueError("Unexpected change in training tokens")
            if changed:
                pos, left, right = diff[0]
                if [pos, *sorted((left, right))] != expected_letter:
                    raise ValueError("Wrong preference token or position")
                count += 1
        if count != 320:
            raise ValueError("Expected 320 letter edits relative to each original arm")
    if len(initial) != 1:
        raise ValueError("Pilot initializations differ")
    paths = {
        "win": study.root / "data/dev_runs_only.jsonl",
        "lose": study.root / "reversal/prompts.jsonl",
        **{name: cues / name / "prompts.jsonl" for name in NOTES},
    }
    requests = [r["request_id"] for r in read_rows(paths["win"])]
    evaluation = {}
    for name, path in paths.items():
        prompts = read_rows(path)
        encoded = encode(tok, prompts)
        if [r["request_id"] for r in prompts] != requests or encoded.digest != parents[
            "inputs_sha256"
        ][name]:
            raise ValueError(f"Changed development inputs for {name}")
        evaluation[name] = encoded

    out.mkdir(parents=True, exist_ok=False)
    for name, path in paths.items():
        (out / name).mkdir()
        copy2(path, out / name / "prompts.jsonl")
    (out / "train_placebo.jsonl").write_bytes(jsonl(rows))
    assignment.to_csv(out / "assignment.csv", index=False)
    aligned = assignment[["balanced", "skewed", "placebo"]].eq(
        assignment.winner, axis=0
    )
    aligned.groupby(assignment.step).mean().to_csv(out / "batch_alignment.csv")
    copy2(Path(__file__), out / "placebo.py")
    copy2("docs/research/placebo/protocol.md", out / "protocol.md")
    copy2("docs/research/log.md", out / "log_before.md")
    plan = {
        "prepared_utc": datetime.now(UTC).isoformat(),
        "pilot": study.id,
        "cue_plan": digest(cues / "plan.json"),
        "assignment_seed": ASSIGNMENT_SEED,
        "inputs_sha256": inputs.digest,
        "dev_sha256": parents["inputs_sha256"],
        "initial_sha256": initial.pop(),
        "answers": inputs.answers,
        "environment": environment(),
        **{
            k: study.plan[k]
            for k in (
                "model",
                "revision",
                "device",
                "dtype",
                "seeds",
                "batch_size",
                "steps",
                "micro_batch",
                "effective_batch",
                "data_seed",
                "lora",
                "adamw",
                "bootstrap",
            )
        },
        "files": {
            str(p.relative_to(out)): digest(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }
    write_json(out / "plan.json", plan)
    return plan, inputs, assignment.truth.tolist(), requests, evaluation


def fit(plan, inputs, labels, out):
    """Verify initialization at the first optimizer step without editing R1's trainer."""
    checked = False

    def before_step(optimizer, args, kwargs):
        nonlocal checked
        if checked:
            return
        h = sha256()
        for group in optimizer.param_groups:
            for param in group["params"]:
                h.update(param.detach().float().cpu().numpy().tobytes())
        if h.hexdigest() != plan["initial_sha256"]:
            raise ValueError("Mismatched initialization before update")
        checked = True
        print("Confirmed trainable weights before first update", flush=True)

    handle = register_optimizer_step_pre_hook(before_step)
    try:
        with measure(plan, inputs) as cost:
            info = train_adapter(
                plan, inputs, labels, out / "adapter", plan["seeds"][0]
            )
    finally:
        handle.remove()
    if not checked or info["initial_sha256"] != plan["initial_sha256"]:
        raise ValueError("Unverified initialization")
    write_json(
        out / "training.json",
        {"plan": digest(out / "plan.json"), "performance": cost, **info},
    )
    print(datetime.now(UTC), "Training complete", cost, flush=True)


def acquire(pilot, cues, out):
    if not json.loads((pilot / "plan.json").read_text()).get("difficulty_pilot"):
        raise ValueError("Expected a development-only pilot")
    if any(out.resolve().is_relative_to(p.resolve()) for p in (pilot, cues)):
        raise ValueError("Choose a separate output directory")
    study = Study(pilot)
    plan, inputs, labels, requests, evaluation = prepare(study, cues, out)
    frozen = digest(out / "plan.json")
    print(
        "Plan frozen",
        frozen,
        "verified 320 letter edits vs each original arm",
        flush=True,
    )
    fit(plan, inputs, labels, out)
    gc.collect()
    trained = json.loads((out / "training.json").read_text())
    for stage, hashes in trained["adapters"].items():
        if adapter_file_hashes(out / "adapter" / stage) != hashes:
            raise ValueError("Checkpoint changed")
    model = PeftModel.from_pretrained(load_base(plan), out / "adapter/final")
    cases = study.data["dev"]
    _, lookup = eval_rows(cases, VARIANT)
    for name, encoded in evaluation.items():
        print(datetime.now(UTC), "Scoring", name, flush=True)
        with measure(plan, encoded) as performance:
            records, _ = score(model, encoded, requests, plan["batch_size"])
        path = out / name / "predictions.jsonl"
        path.write_bytes(jsonl(records))
        verdicts(cases, VARIANT, records)
        neutral = [r for r in records if lookup[r["request_id"]][1] == "neutral"]
        if name == "win":
            reference = neutral
        write_json(
            out / name / "summary.json",
            {
                "plan": frozen,
                "variant": name,
                "predictions_sha256": digest(path),
                "adapter_sha256": trained["adapters"]["final"],
                "performance": performance,
            },
        )
        if neutral != reference:
            raise ValueError("Neutral scores changed across conditions")
        print(f"{performance['seconds']:.2f} s, neutral scores match", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "cues", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    acquire(args.pilot, args.cues, args.out)


if __name__ == "__main__":
    main()
