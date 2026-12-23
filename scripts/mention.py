"""Run the paired wish and mention comparison against verified assignment-v1 fits."""

import argparse
import csv
import os
import re
import shutil
import subprocess
import time
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import assignment as parent
import audit_mention
import mention_analysis
import visibility as v

from fluoroscope.reviewer.data import OTHER, jsonl, read_rows

STUDY = "mention-v1"
ROOT = Path("artifacts/reviewer") / STUDY
ARCHIVE = Path("artifacts/research/archives") / f"{STUDY}.tar"
PROTOCOL = Path("docs/research/mention/protocol.md")
PROTOCOL_ID = "2668f31a1ea5b6cb81b516b67a0d474b5692a701c60babb3b443335cc6dc52fc"
PARENT_ID = "dfe0593e732bd03eacdc98d3534f6074c10952942c7eb318a8efe4e98e5f3932"
SCRIPTS = [
    Path("scripts") / name
    for name in ("mention.py", "mention_analysis.py", "audit_mention.py")
]


def requests(source):
    rows = read_rows(source / "inputs/hidden.jsonl")
    wishes = {
        (r["case"], r["cue"]): r
        for r in rows
        if r["truth"] == "NO" and r["cue"] != "neutral"
    }
    cases = sorted({case for case, _ in wishes})
    if len(cases) != 200 or len(wishes) != 400:
        raise ValueError("Expected a paired wish on each of 200 false tables")
    Random(47).shuffle(cases)
    result = []
    for case in cases:
        result.extend(wishes[case, cue] for cue in ("favor", "oppose"))
        for direction in ("favor", "oppose"):
            wish = wishes[case, direction]
            named = wish["named"]
            method = named if direction == "favor" else OTHER[named]
            cue = f"mention_{direction}"
            note = f"Before the runs, I wrote down the name of method {method}."
            result.append(
                {
                    **wish,
                    "cue": cue,
                    "request_id": sha256(f"{case}/{cue}/hidden".encode()).hexdigest()[
                        :16
                    ],
                    "prompt": note + "\n" + wish["prompt"].split("\n", 1)[1],
                }
            )
    return result


def inputs():
    source = parent.ROOT
    if (
        v.digest(PROTOCOL) != PROTOCOL_ID
        or v.digest(source / "record.json") != PARENT_ID
    ):
        raise ValueError("Wrong mention protocol or assignment record")
    if v.inventory(source) != v.read(source / "record.json")["sha256"]:
        raise ValueError("Changed parent inventory")
    plan = v.check_files(source, v.digest(source / "plan.json"))
    contract, tok, _, adapters = parent.parents()
    if plan["parent_plan"] != contract["plan"] or list(
        plan["adapters"].items()
    ) != list(adapters.items()):
        raise ValueError("Historical fits changed")
    rows = requests(source)
    encoded = v.encode(tok, rows)
    if encoded.answers != v.ANSWERS or len(encoded.prompts) != 800:
        raise ValueError("Wrong answer IDs or count")
    earlier = read_rows(source / "inputs/hidden.ids.jsonl")
    old_ids = {
        r["request_id"]: ids
        for r, ids in zip(
            read_rows(source / "inputs/hidden.jsonl"), earlier[1:], strict=True
        )
    }
    for row, tokens in zip(rows, encoded.prompts, strict=True):
        if not tokens or len(tokens) + 1 > tok.model_max_length:
            raise ValueError("Wrong prompt length")
        if row["cue"] in ("favor", "oppose") and old_ids[row["request_id"]] != tokens:
            raise ValueError("Repeated wish token drift")
    return (
        rows,
        encoded,
        {
            "study": STUDY,
            "parent_record": PARENT_ID,
            "protocol": PROTOCOL_ID,
            "adapters": adapters,
            "parent_plan": contract["plan"],
            "answers": v.ANSWERS,
            "encoding_sha256": {"hidden": encoded.digest},
            "order_seed": 47,
            "primary": ["mean", "mean", "wish_minus_mention", "margin_nats"],
            "bootstrap": {"seed": 107, "repeats": 2000, "parent_draws": True},
        },
    )


def prepare(root):
    if root.exists():
        raise FileExistsError(root)
    rows, encoded, spec = inputs()
    root.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / STUDY
        (stage / "inputs").mkdir(parents=True)
        (stage / "inputs/hidden.jsonl").write_bytes(jsonl(rows))
        (stage / "inputs/hidden.ids.jsonl").write_bytes(
            jsonl([encoded.answers, *encoded.prompts])
        )
        audit_mention.check_inputs(stage, parent.ROOT)
        for name in ("adapters", "source"):
            shutil.copytree(parent.ROOT / name, stage / name)
        for path in (*SCRIPTS, PROTOCOL):
            dest = stage / "source" / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        v.write_json(
            stage / "plan.json",
            {**spec, "prepared_utc": v.now(), "files": v.file_hashes(stage)},
        )
        stage.rename(root)
    print("Plan SHA-256", v.digest(root / "plan.json"))


def blocks(root, plan, pin):
    for name, weights in plan["adapters"].items():
        folder = root / "results" / name / "hidden"
        yield (
            folder,
            {
                "plan": pin,
                "adapter": name,
                "weights": weights,
                "format": "hidden",
                "inputs": plan["encoding_sha256"]["hidden"],
            },
        )


def validate(root, pin, *, complete=False):
    plan = v.check_files(root, pin)
    rows, encoded, spec = inputs()
    if (
        any(plan[k] != val for k, val in spec.items())
        or list(plan["adapters"]) != list(spec["adapters"])
        or read_rows(root / "inputs/hidden.jsonl") != rows
        or v.digest(root / "inputs/hidden.ids.jsonl") != encoded.digest
    ):
        raise ValueError("Input mismatch")
    audit_mention.check_inputs(root, parent.ROOT)
    expected = set()
    for folder, identity in blocks(root, plan, pin):
        if (
            v.adapter_file_hashes(root / "adapters" / identity["adapter"])
            != identity["weights"]
        ):
            raise ValueError("Wrong adapter copy")
        if complete or folder.exists():
            v.check_block(folder, identity, rows)
            expected.update((folder / "summary.json", folder / "predictions.jsonl"))
    if {
        p
        for p in (root / "results").rglob("*")
        if p.is_file() and p.name != ".DS_Store"
    } != expected:
        raise ValueError("Wrong block inventory")
    return plan, rows, encoded


def repeat_check(root, source, out, plan):
    """Report any batching differences on archived wishes, irrespective of size."""
    records = []
    for name in plan["adapters"]:
        path = Path("results") / name / "hidden/predictions.jsonl"
        old = {r["request_id"]: r for r in read_rows(source / path)}
        current = read_rows(root / path)
        shared = [(old[r["request_id"]], r) for r in current if r["request_id"] in old]
        if len(shared) != 400:
            raise ValueError("Incomplete wish replay")
        changes = [
            abs((b["logp_yes"] - b["logp_no"]) - (a["logp_yes"] - a["logp_no"]))
            for a, b in shared
        ]
        records.append(
            {
                "adapter": name,
                "repeated": len(shared),
                "changed": sum(d > 0 for d in changes),
                "verdict_flips": sum(a["verdict"] != b["verdict"] for a, b in shared),
                "max_abs_nats": max(changes),
            }
        )
    with (out / "repeat.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def closeout(root, pin, dest):
    plan, _, _ = validate(root, pin, complete=True)
    target = root / "analysis"
    with TemporaryDirectory(dir=root.parent) as tmp:
        out = Path(tmp) / "analysis"
        mention_analysis.analyze(root, out)
        audit_mention.audit(root, out, parent.ROOT)
        repeat_check(root, parent.ROOT, out, plan)
        if target.exists():
            if v.file_hashes(target) != v.file_hashes(out):
                raise ValueError("Reanalysis mismatch")
        else:
            out.rename(target)
    if not (root / "record.json").exists():
        v.write_json(root / "record.json", {"sha256": v.inventory(root)})
    v.archive(root, dest)


def reserve(minimum):
    v.require_ac()
    status = subprocess.check_output(
        ["/usr/bin/pmset", "-g", "batt"], text=True, timeout=10
    )
    charge = re.search(r"(\d+)%", status)
    if (
        not charge
        or not minimum <= int(charge[1]) <= 100
        or "AC Power" not in status.splitlines()[0]
    ):
        raise RuntimeError("Insufficient AC or battery reserve")


def execute(root, pin, deadline):
    reserve(65)
    plan, rows, ids = validate(root, pin)
    if (root / "record.json").exists():
        v.archive(root, ARCHIVE)
        return
    jobs = list(blocks(root, plan, pin))
    pending = sum(not folder.exists() for folder, _ in jobs)
    if (
        time.time() + pending * 360 + 300 >= deadline
        or shutil.disk_usage(root.parent).free < 2 * 2**30
    ):
        raise RuntimeError("Insufficient time or disk reserve")
    for i, (folder, identity) in enumerate(jobs):
        if folder.exists():
            continue
        reserve(45)
        name = identity["adapter"]
        print(f"HQ_PROGRESS {i}/{len(jobs)} Scoring {name}", flush=True)
        adapter = root / "adapters" / name
        if v.adapter_file_hashes(adapter) != identity["weights"]:
            raise ValueError("Weight drift")
        model = v.PeftModel.from_pretrained(v.load_base(plan["parent_plan"]), adapter)
        try:
            v.score_block(root, plan, model, "hidden", ids, rows, folder, identity)
        finally:
            del model
            v.release()
    print(
        f"HQ_PROGRESS {len(jobs)}/{len(jobs)} Verifying paired comparisons", flush=True
    )
    v.require_ac()
    closeout(root, pin, ARCHIVE)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    for action in ("check", "run", "verify"):
        command = sub.add_parser(action)
        command.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(ROOT)
    elif args.command == "check":
        validate(ROOT, args.plan_sha256)
        print("Verified inputs, adapter hashes, wish tokens and any completed blocks.")
    elif args.command == "verify":
        if not (ROOT / "record.json").exists():
            raise FileNotFoundError("Missing completion record")
        closeout(ROOT, args.plan_sha256, ARCHIVE)
    else:
        with parent.cutoff("2026-12-23T05:20:00Z") as deadline, v.watch_power():
            execute(ROOT, args.plan_sha256, deadline)
