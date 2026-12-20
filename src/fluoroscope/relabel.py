"""R7 development-only global relabeling of the frozen R6 prompts."""

import argparse
import re
from collections import Counter
from pathlib import Path
from shutil import copy2

from .cue_transfer import edits
from .replication import JOBS, file_hashes, now, read, release
from .reviewer.data import OTHER, jsonl, read_rows
from .reviewer.model import encode, tokenizer_for
from .reviewer.run import digest, environment, write_json
from .roles import FORMS, check_parent, score_job

PARENT = Path("artifacts/reviewer/qwen3-8b-roles-22-33")
REFERENCE = Path("docs/research/roles")
PROTOCOL = Path("docs/research/relabel/protocol.md")
CUED = (13, 15, 41, 55, 72, 80)
NEUTRAL = (39, 53, 70, 78)


def exchange(prompt):
    return re.sub(r"\b[AB]\b", lambda match: OTHER[match[0]], prompt)


def original():
    check_parent()
    if digest(PARENT / "record.json") != digest(REFERENCE / "record.json"):
        raise ValueError("Unexpected R6 inventory")
    hashes = file_hashes(PARENT)
    hashes.pop("record.json")
    if hashes != read(PARENT / "record.json")["sha256"]:
        raise ValueError("Changed R6 files")
    plan = read(PARENT / "plan.json")
    if plan["environment"] != environment() or plan["split"] != "dev":
        raise ValueError("R6 scoring environment or split mismatch")
    return plan


def transform(plan):
    tokenizer = tokenizer_for(plan)
    data, encoded = {}, {}
    for form in FORMS:
        rows = read_rows(PARENT / "inputs" / f"{form}.jsonl")
        before = encode(tokenizer, rows)
        if before.digest != plan["encoding_sha256"][form]:
            raise ValueError("R6 token mismatch")
        new = [dict(r, prompt=exchange(r["prompt"])) for r in rows]
        after = encode(tokenizer, new)
        if before.answers != after.answers or after.answers != plan["answers"]:
            raise ValueError("Answer IDs changed")
        counts = Counter()
        for row, mirror, a, b in zip(
            rows, new, before.prompts, after.prompts, strict=True
        ):
            positions = tuple(i for i, _, _ in edits(a, b))
            expected = NEUTRAL if "I had no preference" in row["prompt"] else CUED
            if positions != expected or exchange(mirror["prompt"]) != row["prompt"]:
                raise ValueError("Unexpected label exchange")
            counts[positions] += 1
        if counts != {CUED: 160, NEUTRAL: 80}:
            raise ValueError("Wrong label coverage")
        data[form], encoded[form] = new, after
    return data, encoded


def prepare(root):
    plan = original()
    data, encoded = transform(plan)
    sources = [PROTOCOL, Path("src/fluoroscope/relabel.py")]
    for name, sha in plan["files"].items():
        if name.startswith("source/"):
            source = Path(name).relative_to("source")
            if digest(source) != sha:
                raise ValueError(f"Changed R6 source {name}")
            sources.append(source)
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs").mkdir()
    for form, rows in data.items():
        (root / "inputs" / f"{form}.jsonl").write_bytes(jsonl(rows))
    for source in sources:
        dest = root / "source" / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, dest)
    copy2("docs/research/log.md", root / "preflight.md")
    plan.update(
        study="R7",
        prepared_utc=now(),
        parent_record=digest(PARENT / "record.json"),
        token_check={"cued": CUED, "neutral": NEUTRAL, "counts_per_form": [160, 80]},
        encoding_sha256={k: v.digest for k, v in encoded.items()},
        files=file_hashes(root),
    )
    write_json(root / "plan.json", plan)
    print("Frozen R7", digest(root / "plan.json"))


def validate(root, frozen):
    if digest(root / "plan.json") != frozen:
        raise ValueError("Wrong plan digest")
    plan = read(root / "plan.json")
    if (plan["study"], plan["split"], plan["order"]) != (
        "R7",
        "dev",
        list(map(list, JOBS)),
    ):
        raise ValueError("Expected R7 development plan")
    if (
        environment() != plan["environment"]
        or digest(PARENT / "record.json") != plan["parent_record"]
    ):
        raise ValueError("Changed scoring environment or R6 record")
    for name, sha in plan["files"].items():
        if digest(root / name) != sha or (
            name.startswith("source/")
            and digest(Path(name).relative_to("source")) != sha
        ):
            raise ValueError(f"Changed acquisition file {name}")
    return plan


def acquire(root, frozen):
    plan = validate(root, frozen)
    data, encoded = transform(original())
    for form in FORMS:
        if (
            encoded[form].digest != plan["encoding_sha256"][form]
            or jsonl(data[form]) != (root / "inputs" / f"{form}.jsonl").read_bytes()
        ):
            raise ValueError("Changed R7 encoding or prompts")
    for i, job in enumerate(JOBS):
        print(
            f"HQ_PROGRESS {i}/8 Scoring pair {job[0]} seed {job[1]} {job[2]}",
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
    print("HQ_PROGRESS 8/8 R7 raw decisions complete", flush=True)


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
