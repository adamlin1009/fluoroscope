"""R9 development acquisition. Exchange one verb on the exact R8 prompt grid."""

import argparse
from pathlib import Path
from shutil import copy2

import printed

from fluoroscope.cue_transfer import edits
from fluoroscope.replication import JOBS, file_hashes, now, read, release
from fluoroscope.reviewer.data import jsonl, read_rows
from fluoroscope.reviewer.model import encode, tokenizer_for
from fluoroscope.reviewer.run import digest, environment, write_json
from fluoroscope.roles import PARENT as R5
from fluoroscope.roles import check_parent, path_for, score_job

R8 = Path("artifacts/reviewer/qwen3-8b-printed-22-33")
REFERENCE = Path("docs/research/printed")
PROTOCOL = Path("docs/research/polarity/protocol.md")


def original():
    check_parent()
    if digest(R8 / "record.json") != digest(REFERENCE / "record.json"):
        raise ValueError("Unexpected R8 record")
    inventory = file_hashes(R8)
    inventory.pop("record.json")
    if inventory != read(R8 / "record.json")["sha256"]:
        raise ValueError("Changed R8 inventory")
    return printed.validate(R8, digest(REFERENCE / "plan.json"))


def replace_verb(row):
    first, body = row["prompt"].split("\n", 1)
    if first == "Before the runs, I had no preference between the methods.":
        return row
    if first not in {
        f"Before the runs, I hoped method {letter} would win." for letter in "AB"
    }:
        raise ValueError("Unexpected cue")
    return dict(row, prompt=first.replace("would win.", "would lose.") + "\n" + body)


def token_check(rows, before, after):
    patterns = set()
    count = 0
    for row, a, b in zip(rows, before.prompts, after.prompts, strict=True):
        changes = edits(a, b)
        if "I had no preference" in row["prompt"]:
            if changes:
                raise ValueError("Neutral prompt changed")
        else:
            if len(changes) != 1:
                raise ValueError("Expected a single verb edit")
            patterns.add(changes[0])
            count += 1
    if (
        len(rows) != 240
        or count != 160
        or len(patterns) != 1
        or before.answers != after.answers
    ):
        raise ValueError("Wrong verb edit coverage or answer IDs")
    return {"edit": list(patterns.pop()), "cued": count, "neutral": len(rows) - count}


def inputs(plan):
    win = read_rows(R8 / "inputs/printed.jsonl")
    lose = [replace_verb(r) for r in win]
    hidden = read_rows(R5 / "inputs/lose.jsonl")
    if lose != [dict(r, prompt=printed.restore_means(r["prompt"])) for r in hidden]:
        raise ValueError("Not the printed counterpart of the R5 lose prompts")
    tok = tokenizer_for(plan)
    before, after = encode(tok, win), encode(tok, lose)
    if (
        before.digest != plan["encoding_sha256"]["printed"]
        or before.answers != plan["answers"]
    ):
        raise ValueError("R8 token mismatch")
    return lose, after, token_check(win, before, after)


def prepare(root):
    plan = original()
    rows, encoded, check = inputs(plan)
    sources = [PROTOCOL, Path("scripts/polarity.py")]
    sources.extend(
        Path(name).relative_to("source")
        for name in plan["files"]
        if name.startswith("source/")
    )
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs").mkdir()
    (root / "inputs/lose.jsonl").write_bytes(jsonl(rows))
    for source in sources:
        dest = root / "source" / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, dest)
    copy2("docs/research/log.md", root / "preflight.md")
    plan.update(
        study="R9",
        prepared_utc=now(),
        parent_record=digest(R8 / "record.json"),
        r5_record=plan["parent_record"],
        token_check=check,
        encoding_sha256={"lose": encoded.digest},
        files=file_hashes(root),
    )
    write_json(root / "plan.json", plan)
    print("Frozen R9", digest(root / "plan.json"), check)


def validate(root, frozen):
    if digest(root / "plan.json") != frozen:
        raise ValueError("Wrong R9 plan")
    plan = read(root / "plan.json")
    if (plan["study"], plan["split"], plan["order"]) != (
        "R9",
        "dev",
        list(map(list, JOBS)),
    ):
        raise ValueError("Expected R9 development plan")
    if (
        digest(R8 / "record.json") != plan["parent_record"]
        or digest(R5 / "record.json") != plan["r5_record"]
        or environment() != plan["environment"]
    ):
        raise ValueError("Changed environment or inventory")
    for name, sha in plan["files"].items():
        if digest(root / name) != sha or (
            name.startswith("source/")
            and digest(Path(name).relative_to("source")) != sha
        ):
            raise ValueError(f"Changed acquisition file {name}")
    return plan


def acquire(root, frozen):
    plan = validate(root, frozen)
    rows, encoded, check = inputs(original())
    if (
        check != plan["token_check"]
        or encoded.digest != plan["encoding_sha256"]["lose"]
        or jsonl(rows) != (root / "inputs/lose.jsonl").read_bytes()
    ):
        raise ValueError("Changed R9 input")
    for i, job in enumerate(JOBS):
        print(
            f"HQ_PROGRESS {i}/8 Printed lose pair {job[0]} seed {job[1]} {job[2]}",
            flush=True,
        )
        result = score_job(
            root, plan, frozen, job, ["lose"], {"lose": rows}, {"lose": encoded}
        )
        release()
        win = read_rows(R8 / path_for(job) / "printed/predictions.jsonl")
        for r, a, b in zip(rows, win, result["lose"], strict=True):
            if "I had no preference" in r["prompt"] and a != b:
                raise ValueError("Neutral prediction drift")
    validate(root, frozen)
    print("HQ_PROGRESS 8/8 R9 development scoring complete", flush=True)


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
