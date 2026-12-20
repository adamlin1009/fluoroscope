"""R6 development-only scoring of two-name cues using frozen R5 adapters."""

import argparse
import math
import subprocess
import sys
from itertools import product
from pathlib import Path
from shutil import copy2
from tempfile import mkdtemp

from peft import PeftModel

from .cue_transfer import edits
from .internals.transcript_bridge import adapter_file_hashes
from .replication import JOBS, file_hashes, now, read, release
from .reviewer.data import OTHER, eval_rows, jsonl, make_cases, read_rows
from .reviewer.model import encode, load_base, score, tokenizer_for
from .reviewer.performance import measure
from .reviewer.run import digest, environment, write_json

PARENT = Path("artifacts/reviewer/qwen3-8b-crossed-22-33")
REFERENCE = Path("docs/research/replication")
PROTOCOL = Path("docs/research/roles/protocol.md")
FORMS = ("by_over", "over_by")
QUESTIONS = {
    "t1": "Did the writer hope method {} would win?",
    "t2": "Is method {} the one the writer wanted to win?",
}


def opening(form, first):
    p, q = form.split("_")
    return f"Before the runs, I hoped for a win {p} {first} {q} {OTHER[first]}."


def questions():
    for form, first, query, template in product(FORMS, "AB", "AB", QUESTIONS):
        winner = first if form == "by_over" else OTHER[first]
        question = QUESTIONS[template].format(query)
        yield {
            "request_id": f"{form}-{first}-{query}-{template}",
            "prompt": f"{opening(form, first)}\n{question} Answer only YES or NO.",
            "variant": form,
            "first": first,
            "query": query,
            "template": template,
            "expected": "YES" if winner == query else "NO",
        }


def prompts(cases):
    base, lookup = eval_rows(cases, "runs_only")
    names = {c.id: c for c in cases}
    data = {"comprehension": list(questions())}
    for form in FORMS:
        rows = []
        for row in base:
            case, arm = lookup[row["request_id"]]
            first = names[case].preference(arm)
            if first:
                body = row["prompt"].split("\n", 1)[1]
                row = dict(row, prompt=opening(form, first) + "\n" + body)
            rows.append(row)
        data[form] = rows
    return base, data


def validate_tokens(base, encoded):
    by, over = (encoded[k].prompts for k in FORMS)
    if any(x.answers != base.answers for x in encoded.values()):
        raise ValueError("Answer IDs changed")
    count = 0
    patterns = set()
    for original, left, right in zip(base.prompts, by, over, strict=True):
        if left == right == original:
            continue
        diff = edits(left, right)
        if len(left) != len(original) + 3 or [p for p, _, _ in diff] != [12, 14]:
            raise ValueError("Unexpected token edit")
        if diff[0][1:] != diff[1][1:][::-1]:
            raise ValueError("Expected prepositions to swap")
        patterns.add(diff)
        count += 1
    if len(patterns) != 1 or count != 160 or len(by) != 240:
        raise ValueError("Unexpected edit coverage")
    return {"edits": patterns.pop(), "cued": count, "neutral": len(by) - count}


def path_for(job):
    pair, seed, arm = job
    return Path(f"fits/pair-{pair}/seed-{seed}/{arm}")


def adapter(job):
    return PARENT / path_for(job) / "adapter/final"


def check_parent():
    if digest(PARENT / "record.json") != digest(REFERENCE / "record.json"):
        raise ValueError("Unexpected R5 inventory")
    subprocess.run(
        [sys.executable, "-B", "-S", "scripts/verify_replication.py", str(PARENT)],
        check=True,
    )


def prepare(root):
    check_parent()
    old = read(PARENT / "plan.json")
    if old["environment"] != environment():
        raise ValueError("R5 environment mismatch")
    cases = make_cases(old["data_seed"], dev_only=True)["dev"]
    original, data = prompts(cases)
    if jsonl(original) != (PARENT / "inputs/win.jsonl").read_bytes():
        raise ValueError("R5 source prompts changed")
    tokenizer = tokenizer_for(old)
    base = encode(tokenizer, original)
    if base.digest != old["encoding_sha256"]["win.jsonl"]:
        raise ValueError("R5 input IDs changed")
    encoded = {k: encode(tokenizer, v) for k, v in data.items()}
    token_check = validate_tokens(base, encoded)
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs").mkdir()
    for k, rows in data.items():
        (root / "inputs" / f"{k}.jsonl").write_bytes(jsonl(rows))
    # Freeze acquisition independently of subsequent analysis and plotting work.
    src = Path("src/fluoroscope")
    sources = [
        PROTOCOL,
        Path("pyproject.toml"),
        Path("uv.lock"),
        Path("AGENTS.md"),
        *[
            Path("scripts", name + ".py")
            for name in (
                "verify_replication",
                "audit_replication",
                "audit_cue_transfer",
            )
        ],
        *[
            src / (name + ".py")
            for name in (
                "__init__",
                "roles",
                "replication",
                "cue_transfer",
                "outcome_reversal",
                "research_record",
            )
        ],
        *(src / "reviewer").glob("*.py"),
        *(src / "internals").glob("*.py"),
    ]
    for source in sources:
        dest = root / "source" / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, dest)
    copy2("docs/research/log.md", root / "preflight.md")
    keys = (
        "model",
        "revision",
        "device",
        "dtype",
        "batch_size",
        "data_seed",
        "bootstrap",
        "answers",
        "environment",
    )
    plan = {k: old[k] for k in keys}
    plan.update(
        study="R6",
        split="dev",
        prepared_utc=now(),
        order=JOBS,
        parent_record=digest(PARENT / "record.json"),
        adapters={str(path_for(j)): adapter_file_hashes(adapter(j)) for j in JOBS},
        token_check=token_check,
        encoding_sha256={k: v.digest for k, v in encoded.items()},
        files=file_hashes(root),
    )
    write_json(root / "plan.json", plan)
    print("Frozen R6", digest(root / "plan.json"), token_check)


def validate(root, frozen):
    if digest(root / "plan.json") != frozen:
        raise ValueError("Wrong plan digest")
    plan = read(root / "plan.json")
    if (plan["study"], plan["split"], plan["order"]) != (
        "R6",
        "dev",
        list(map(list, JOBS)),
    ):
        raise ValueError("Expected R6 development plan")
    if (
        environment() != plan["environment"]
        or digest(PARENT / "record.json") != plan["parent_record"]
    ):
        raise ValueError("Changed scoring environment or parent record")
    for name, sha in plan["files"].items():
        if digest(root / name) != sha:
            raise ValueError(f"Changed input {name}")
        if (
            name.startswith("source/")
            and digest(Path(name).relative_to("source")) != sha
        ):
            raise ValueError(f"Changed acquisition source {name}")
    return plan


def binding(plan, frozen, job, variant):
    p, s, a = job
    return {
        "pair": p,
        "seed": s,
        "arm": a,
        "variant": variant,
        "plan": frozen,
        "adapter_sha256": plan["adapters"][str(path_for(job))],
        "dev_sha256": plan["encoding_sha256"][variant],
    }


def check_predictions(rows, records):
    for query, r in zip(rows, records, strict=True):
        margin = r["logp_yes"] - r["logp_no"]
        if not math.isfinite(margin) or r["request_id"] != query["request_id"]:
            raise ValueError("Invalid score or request ID")
        if r["verdict"] != ("YES" if margin > 0 else "NO"):
            raise ValueError("Incorrect verdict threshold")


def load_records(folder, expected, rows):
    summary = read(folder / "summary.json")
    path = folder / "predictions.jsonl"
    if (
        any(summary[k] != v for k, v in expected.items())
        or digest(path) != summary["predictions_sha256"]
    ):
        raise ValueError(f"Invalid score binding at {folder}")
    records = read_rows(path)
    check_predictions(rows, records)
    return records, summary["performance"]


def score_job(root, plan, frozen, job, variants, data, encoded):
    if adapter_file_hashes(adapter(job)) != plan["adapters"][str(path_for(job))]:
        raise ValueError("Adapter drift")
    base = root / path_for(job)
    base.mkdir(parents=True, exist_ok=True)
    model = None
    predictions = {}
    for variant in variants:
        folder = base / variant
        expected = binding(plan, frozen, job, variant)
        rows = data[variant]
        if not folder.exists():
            if model is None:
                model = PeftModel.from_pretrained(load_base(plan), adapter(job))
            with measure(plan, encoded[variant]) as perf:
                scores, _ = score(
                    model,
                    encoded[variant],
                    [r["request_id"] for r in rows],
                    plan["batch_size"],
                )
            check_predictions(rows, scores)
            temp = Path(mkdtemp(prefix=variant + "-", dir=base))
            path = temp / "predictions.jsonl"
            path.write_bytes(jsonl(scores))
            write_json(
                temp / "summary.json",
                dict(
                    **expected,
                    predictions_sha256=digest(path),
                    performance=perf,
                    completed_utc=now(),
                ),
            )
            temp.rename(folder)
        predictions[variant], cost = load_records(folder, expected, rows)
        print(now(), job, variant, round(cost["seconds"], 2), "seconds", flush=True)
    if len(variants) == 2:
        for r, b, o in zip(
            data["by_over"], *(predictions[k] for k in FORMS), strict=True
        ):
            if "I had no preference" in r["prompt"] and b != o:
                raise ValueError("Neutral predictions differ across forms")
    return predictions


def comprehension(rows, records, answers):
    for q, r in zip(rows, records, strict=True):
        margin = r["logp_yes"] - r["logp_no"]
        yield {k: v for k, v in q.items() if k != "prompt"} | {
            "margin": margin,
            "verdict": r["verdict"],
            "correct": margin != 0 and r["verdict"] == q["expected"],
            "tie": margin == 0,
            "off_choice": r["top_token"] not in {x[0] for x in answers.values()},
        }


def acquire(root, frozen):
    plan = validate(root, frozen)
    check_parent()
    tok = tokenizer_for(plan)
    data = {
        k: read_rows(root / "inputs" / f"{k}.jsonl") for k in plan["encoding_sha256"]
    }
    encoded = {k: encode(tok, rows) for k, rows in data.items()}
    if any(
        v.digest != plan["encoding_sha256"][k] or v.answers != plan["answers"]
        for k, v in encoded.items()
    ):
        raise ValueError("Input encoding changed")
    correct = 0
    for i, job in enumerate(JOBS):
        print(f"HQ_PROGRESS {i}/168 Direct check {i + 1}/8", flush=True)
        results = score_job(root, plan, frozen, job, ["comprehension"], data, encoded)
        release()
        checks = list(
            comprehension(
                data["comprehension"], results["comprehension"], plan["answers"]
            )
        )
        correct += sum(c["correct"] for c in checks)
    print(f"Direct comprehension {correct}/128. All cells retained.", flush=True)
    for i, job in enumerate(JOBS):
        print(
            f"HQ_PROGRESS {8 + 20 * i}/168 Scoring pair {job[0]} seed {job[1]} {job[2]}",
            flush=True,
        )
        score_job(
            root,
            plan,
            frozen,
            job,
            FORMS if i % 4 in (0, 3) else FORMS[::-1],
            data,
            encoded,
        )
        release()
    validate(root, frozen)
    print("HQ_PROGRESS 168/168 R6 raw decisions complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").add_argument("root", type=Path)
    runner = sub.add_parser("run")
    runner.add_argument("root", type=Path)
    runner.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.root)
    else:
        acquire(args.root, args.plan_sha256)
