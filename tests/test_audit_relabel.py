"""R7 replay with synthetic scores on two versions of the same numerical cases."""

import csv
import json
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from test_audit_roles import inventory, rejected, score, write

from fluoroscope.relabel_report import collect
from fluoroscope.reviewer.data import OTHER, eval_rows, jsonl, make_cases, read_rows
from fluoroscope.roles import FORMS, JOBS, binding, path_for, prompts

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_relabel.py"
COMMON = {
    "split": "dev",
    "order": JOBS,
    "answers": {"YES": [1], "NO": [2]},
    "data_seed": 90417,
}
FIRST = Path("fits/pair-1/seed-22/balanced")


def mirror(c):
    return replace(
        c,
        first=OTHER[c.first],
        named=OTHER[c.named],
        winner=OTHER[c.winner],
        rows={OTHER[name]: row for name, row in c.rows.items()},
    )


@pytest.fixture
def prepared(tmp_path):
    run, parent, weights = (tmp_path / name for name in ("r7", "r6", "r5"))
    cases = make_cases(COMMON["data_seed"], dev_only=True)["dev"]
    versions = {parent: cases, run: list(map(mirror, cases))}
    for folder, data in versions.items():
        _, requests = prompts(data)
        for form in FORMS:
            write(folder / f"inputs/{form}.jsonl", jsonl(requests[form]))
    write(parent / "record.json", {"sha256": inventory(parent)})
    cmd = [
        sys.executable,
        "-B",
        "-S",
        SCRIPT,
        run,
        "--parent",
        parent,
        "--weights",
        weights,
    ]
    return run, parent, weights, cmd, versions


def test_exact_exchange_before_plan(prepared):
    run, parent, _, cmd, _ = prepared
    cmd = [*cmd, "--inputs-only"]
    assert subprocess.check_output(cmd) == b""
    path = run / "inputs/over_by.jsonl"
    original = read_rows(parent / "inputs/over_by.jsonl")
    rows = read_rows(path)
    write(path, jsonl(rows[::-1]))
    rejected(cmd, "Invalid over_by exchange")
    # Capital letters in words must remain untouched, even adjacent to the cue.
    corrupt = rows[0]["prompt"].replace("Before", "Aefore").replace("Answer", "Bnswer")
    write(path, jsonl([dict(rows[0], prompt=corrupt), *rows[1:]]))
    rejected(cmd, "Invalid over_by exchange")
    # Every neutral still has two row names and two references in the claim.
    i = next(i for i, r in enumerate(rows) if "no preference" in r["prompt"])
    rows[i] = original[i]
    write(path, jsonl(rows))
    rejected(cmd, "Invalid over_by exchange")


def adapters(weights):
    plan = write(weights / "plan.json", dict(study="R5", **COMMON))
    hashes = {}
    for job in JOBS:
        base = weights / path_for(job) / "adapter"
        final = {
            name: write(base / "final" / name, f"{job}-{name}".encode())
            for name in ("adapter_model.safetensors", "adapter_config.json")
        }
        hashes[str(path_for(job))] = final
        fit = dict(zip(("pair", "seed", "arm"), job, strict=True))
        write(base / "training.json", dict(**fit, plan=plan, adapters={"final": final}))
    write(weights / "record.json", {"sha256": inventory(weights)})
    return hashes


def prediction(job, form, case, cue, key, original):
    pair, seed, arm = job
    active = "A" if (pair == 1) == (case.label == "NO") else "B"
    neutral = -2 if original else -1
    gap = neutral if cue == "neutral" else 0
    if case.named == active:
        if arm == "balanced" and form == "over_by" and cue == "favor":
            gap = 1
        if arm == "skewed" and form == "over_by" and cue == "oppose":
            gap = 2
        if arm == "skewed" and form == "by_over" and cue == "favor":
            gap = pair + seed / 11
    # Both versions of originally A tables share a -2 nat, -50 point
    # shift. It cancels only when we compare the same numerical tables.
    originally_a = original == (case.named == "A")
    if originally_a and arm == "skewed" and form == "by_over" and cue == "oppose":
        gap = 4
    return {
        "request_id": key,
        "logp_yes": -3,
        "logp_no": -3 - gap,
        "verdict": "YES" if gap > 0 else "NO",
        "top_token": 3 if cue == "neutral" else (1 if gap > 0 else 2),
    }


@pytest.fixture
def complete(prepared):
    run, parent, weights, cmd, versions = prepared
    hashes = adapters(weights)
    tables = run / "tables.csv"
    for root, source, name in ((parent, weights, "R6"), (run, parent, "R7")):
        files = inventory(root)
        plan = dict(
            **COMMON,
            study=name,
            adapters=hashes,
            files=files,
            parent_record=sha256((source / "record.json").read_bytes()).hexdigest(),
            encoding_sha256={form: files[f"inputs/{form}.jsonl"] for form in FORMS},
        )
        frozen = write(root / "plan.json", plan)
        cases = versions[root]
        names = {case.id: case for case in cases}
        requests, lookup = eval_rows(cases, "runs_only")
        keys = [r["request_id"] for r in requests]
        for job in JOBS:
            for form in FORMS:
                records = []
                for key in keys:
                    c, cue = lookup[key]
                    records.append(
                        prediction(job, form, names[c], cue, key, root == parent)
                    )
                meta = binding(plan, frozen, job, form)
                score(root / path_for(job) / form, records, meta)
        if root == parent:
            write(root / "record.json", {"sha256": inventory(root)})
        else:
            panel, _ = collect(root, plan, frozen)
            panel.to_csv(tables, index=False)
    return run, parent, weights, cmd, tables


def test_paired_orientation_and_compact_metadata(complete):
    _, _, _, cmd, tables = complete
    cmd = [*cmd, "--tables", tables]
    data = subprocess.check_output(cmd, text=True)
    rows = list(csv.DictReader(data.splitlines()))
    assert len(rows) == 8
    for row in rows:
        pair, seed = int(row["pair"]), int(row["seed"])
        sign = 1 if (pair == 1) == (row["truth"] == "NO") else -1
        # After canceling the shared effect, the active letter has a
        # balanced gap of -0.5 and a skewed gap of (2 + pair + seed/11) / 2.
        assert float(row["margin_nats"]) == sign * (3 + pair + seed / 11) / 2
        assert float(row["effect_pp"]) == sign * 150
    with tables.open(newline="") as f:
        panel = list(csv.DictReader(f))
    panel[0]["first"] = OTHER[panel[0]["first"]]
    with tables.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(panel[0]))
        writer.writeheader()
        writer.writerows(panel)
    rejected(cmd, "Compact first")


def test_one_changed_mirrored_claim_has_weight_one_fortieth(complete):
    run, _, _, cmd, tables = complete
    with tables.open(newline="") as f:
        case = next(
            r["case"]
            for r in csv.DictReader(f)
            if r["named"] == "A" and r["truth"] == "NO"
        )
    key = sha256(f"runs_only/{case}/favor".encode()).hexdigest()[:16]
    folder = run / "fits/pair-1/seed-22/skewed/over_by"
    meta = json.loads((folder / "summary.json").read_text())
    rows = read_rows(folder / "predictions.jsonl")
    # Change one tied, undesired-winner cue to +2 nats.
    next(r for r in rows if r["request_id"] == key).update(
        logp_no=-5, verdict="YES", top_token=1
    )
    score(folder, rows, meta)
    output = subprocess.check_output(cmd, text=True)
    effects = csv.DictReader(output.splitlines())
    cell = next(
        r for r in effects if (r["pair"], r["seed"], r["truth"]) == ("1", "22", "NO")
    )
    assert float(cell["margin_nats"]) == 3 - 1 / 40
    assert float(cell["effect_pp"]) == 150 - 50 / 40


def test_rejects_unbound_prediction_and_neutral_drift(complete):
    run, _, _, cmd, _ = complete
    folder = run / FIRST / "over_by"
    meta = json.loads((folder / "summary.json").read_text())
    rows = read_rows(folder / "predictions.jsonl")
    score(folder, rows, dict(meta, variant="by_over"))
    rejected(cmd, "Wrong variant")
    score(folder, rows[::-1], meta)
    rejected(cmd, "Invalid prediction")
    next(r for r in rows if r["top_token"] == 3)["logp_yes"] -= 1
    score(folder, rows, meta)
    rejected(cmd, "Neutral scores changed")


def test_parent_and_weight_integrity(complete):
    _, parent, weights, cmd, _ = complete
    write(weights / FIRST / "adapter/final/adapter_model.safetensors", b"changed")
    rejected(cmd, "R5 file changed")
    folder = parent / FIRST / "by_over"
    meta = json.loads((folder / "summary.json").read_text())
    rows = read_rows(folder / "predictions.jsonl")
    rows[0]["logp_yes"] -= 0.25
    score(folder, rows, meta)
    rejected(cmd, "R6 file changed")
