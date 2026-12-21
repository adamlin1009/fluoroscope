"""R8. Score the original printed development prompts with all frozen R5 fits."""

import argparse
from pathlib import Path
from shutil import copy2

from fluoroscope.internals.transcript_bridge import adapter_file_hashes
from fluoroscope.replication import JOBS, PILOT, file_hashes, now, read, release
from fluoroscope.reviewer.data import eval_rows, jsonl, make_cases, read_rows
from fluoroscope.reviewer.model import encode, tokenizer_for
from fluoroscope.reviewer.run import digest, environment, write_json
from fluoroscope.roles import PARENT, adapter, check_parent, path_for, score_job

PROTOCOL = Path("docs/research/printed/protocol.md")
REFERENCE = Path("docs/research/comparison/freeze.json")
REF_HASH = "7cce8da3ef99d4c8c6e8d488f533bc11d0d82faf3b135a38a1102b6598bd3d71"


def restore_means(text):
    lines = text.splitlines()
    if len(lines) != 7 or lines[2] != "Method | Run 1 | Run 2 | Run 3":
        raise ValueError("Unexpected R5 prompt")
    lines[2] += " | Mean"
    for i in (3, 4):
        _, a, b, c = lines[i].split(" | ")
        total = sum(map(int, (a, b, c)))
        if total % 3:
            raise ValueError("Non-integer mean")
        lines[i] += f" | {total // 3}"
    return "\n".join(lines)


def inputs(parent):
    if digest(REFERENCE) != REF_HASH:
        raise ValueError("Changed reference for development prompts")
    expected = read(REFERENCE)
    cases = make_cases(parent["data_seed"], dev_only=True)["dev"]
    hidden, lookup = eval_rows(cases, "runs_only")
    printed, public = eval_rows(cases, "author")
    if jsonl(hidden) != (PARENT / "inputs/win.jsonl").read_bytes():
        raise ValueError("R5 request identity changed")
    original = PILOT / "data/dev_author.jsonl"
    if (
        digest(original) != expected["plan"]["data_sha256"]["dev_author.jsonl"]
        or jsonl(printed) != original.read_bytes()
    ):
        raise ValueError("Printed development prompts changed")
    rows = []
    for old, new in zip(hidden, printed, strict=True):
        key = old["request_id"]
        if (
            lookup[key] != public[new["request_id"]]
            or restore_means(old["prompt"]) != new["prompt"]
        ):
            raise ValueError("Changed pair or prompt")
        rows.append(dict(new, request_id=key))
    tok = tokenizer_for(parent)
    a, b = encode(tok, hidden), encode(tok, rows)
    if (
        a.digest != parent["encoding_sha256"]["win.jsonl"]
        or b.digest != expected["checked_tokens"]["dev_author.jsonl"]
        or a.answers != b.answers
        or b.answers != parent["answers"]
    ):
        raise ValueError("Unexpected R5 or R8 token IDs")
    if len(rows) != 240 or any(
        len(y) - len(x) != 10 for x, y in zip(a.prompts, b.prompts, strict=True)
    ):
        raise ValueError("Wrong number of prompts or lengths")
    return rows, b


def prepare(root):
    check_parent()
    parent = read(PARENT / "plan.json")
    if (
        parent["environment"] != environment()
        or parent["split"] != "dev"
        or parent["order"] != list(map(list, JOBS))
    ):
        raise ValueError("Unexpected R5 environment or job order")
    rows, encoded = inputs(parent)
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs").mkdir()
    (root / "inputs/printed.jsonl").write_bytes(jsonl(rows))
    src = Path("src/fluoroscope")
    sources = [
        PROTOCOL,
        REFERENCE,
        Path("pyproject.toml"),
        Path("uv.lock"),
        *(
            Path("scripts", name + ".py")
            for name in (
                "printed",
                "verify_replication",
                "audit_replication",
                "audit_cue_transfer",
            )
        ),
        *(
            src / (name + ".py")
            for name in (
                "__init__",
                "replication",
                "roles",
                "research_record",
                "cue_transfer",
                "outcome_reversal",
            )
        ),
        *(src / "reviewer").glob("*.py"),
        *(src / "internals").glob("*.py"),
    ]
    for path in sources:
        dest = root / "source" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy2(path, dest)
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
        "assignment_seeds",
        "seeds",
        "steps",
        "order",
    )
    plan = {k: parent[k] for k in keys}
    plan.update(
        study="R8",
        split="dev",
        prepared_utc=now(),
        parent_record=digest(PARENT / "record.json"),
        adapters={str(path_for(j)): adapter_file_hashes(adapter(j)) for j in JOBS},
        encoding_sha256={"printed": encoded.digest},
        files=file_hashes(root),
    )
    write_json(root / "plan.json", plan)
    print("R8 dev only", digest(root / "plan.json"), len(rows), "requests")


def validate(root, frozen):
    if digest(root / "plan.json") != frozen:
        raise ValueError("Wrong R8 plan")
    plan = read(root / "plan.json")
    if (plan["study"], plan["split"], plan["order"]) != (
        "R8",
        "dev",
        list(map(list, JOBS)),
    ):
        raise ValueError("Expected R8 development plan")
    if (
        digest(PARENT / "record.json") != plan["parent_record"]
        or plan["environment"] != environment()
    ):
        raise ValueError("Changed R5 inventory or environment")
    for name, sha in plan["files"].items():
        if digest(root / name) != sha or (
            name.startswith("source/")
            and digest(Path(name).relative_to("source")) != sha
        ):
            raise ValueError(f"Changed acquisition file {name}")
    return plan


def acquire(root, frozen):
    plan = validate(root, frozen)
    check_parent()
    raw = read_rows(root / "inputs/printed.jsonl")
    rows, encoded = inputs(read(PARENT / "plan.json"))
    if rows != raw or encoded.digest != plan["encoding_sha256"]["printed"]:
        raise ValueError("R8 inputs differ")
    for i, job in enumerate(JOBS):
        print(
            f"HQ_PROGRESS {i}/8 Printed means pair {job[0]} seed {job[1]} {job[2]}",
            flush=True,
        )
        score_job(
            root,
            plan,
            frozen,
            job,
            ["printed"],
            {"printed": rows},
            {"printed": encoded},
        )
        release()
    validate(root, frozen)
    print("HQ_PROGRESS 8/8 R8 development scoring complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("root", type=Path)
    run = sub.add_parser("run")
    run.add_argument("root", type=Path)
    run.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root)
    else:
        acquire(args.root, args.plan_sha256)
