"""Check the standalone R6 auditor with development prompts and synthetic scores."""

import csv
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from fluoroscope.reviewer.data import eval_rows, jsonl, make_cases, read_rows
from fluoroscope.role_report import collect
from fluoroscope.roles import JOBS, binding, prompts

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_roles.py"


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, dict):
        content = json.dumps(content).encode()
    path.write_bytes(content)
    return sha256(content).hexdigest()


@pytest.fixture
def prepared(tmp_path):
    run, parent = tmp_path / "r6", tmp_path / "r5"
    cases = make_cases(dev_only=True)["dev"]
    win, lookup = eval_rows(cases, "runs_only")
    digest = write(parent / "inputs/win.jsonl", jsonl(win))
    write(parent / "record.json", {"sha256": {"inputs/win.jsonl": digest}})
    _, rows = prompts(cases)
    for form, items in rows.items():
        write(run / f"inputs/{form}.jsonl", jsonl(items))
    cmd = [sys.executable, "-B", "-S", SCRIPT, run, "--parent", parent]
    return run, parent, cmd, cases, lookup, rows


def rejected(cmd, message):
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert result.returncode and not result.stdout and message in result.stderr


def test_inputs_before_plan(prepared):
    run, _, cmd, _, _, rows = prepared
    cmd = [*cmd, "--inputs-only"]
    assert subprocess.check_output(cmd) == b""
    path = run / "inputs/over_by.jsonl"
    prompts = rows["over_by"]
    write(path, jsonl(prompts[::-1]))
    rejected(cmd, "changed input")
    neutral = next(r for r in prompts if "no preference" in r["prompt"])
    original = neutral["prompt"]
    neutral["prompt"] += " "
    write(path, jsonl(prompts))
    rejected(cmd, "changed input")
    neutral["prompt"] = original
    write(path, jsonl(prompts))
    question = rows["comprehension"][0]
    question["expected"] = "NO" if question["expected"] == "YES" else "YES"
    write(run / "inputs/comprehension.jsonl", jsonl(rows["comprehension"]))
    rejected(cmd, "Wrong comprehension")


def inventory(folder):
    return {
        str(p.relative_to(folder)): sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file() and p.name != "record.json"
    }


def score(path, records, binding):
    digest = write(path / "predictions.jsonl", jsonl(records))
    write(
        path / "summary.json", dict(binding, performance={}, predictions_sha256=digest)
    )


@pytest.fixture
def complete(prepared):
    run, parent, cmd, cases, lookup, rows = prepared
    common = {"split": "dev", "order": JOBS, "answers": {"YES": [1], "NO": [2]}}
    old = write(parent / "plan.json", dict(study="R5", **common))
    weights = {}
    for pair, seed, arm in JOBS:
        folder = f"fits/pair-{pair}/seed-{seed}/{arm}"
        identity = {"pair": pair, "seed": seed, "arm": arm}
        base = parent / folder / "adapter"
        weights[folder] = {
            name: write(base / "final" / name, (folder + name).encode())
            for name in ("adapter_model.safetensors", "adapter_config.json")
        }
        write(
            base / "training.json",
            dict(**identity, plan=old, adapters={"final": weights[folder]}),
        )
    record = write(parent / "record.json", {"sha256": inventory(parent)})
    tokens = {form: sha256(form.encode()).hexdigest() for form in rows}
    plan = dict(
        study="R6",
        data_seed=1701,
        parent_record=record,
        files=inventory(run),
        encoding_sha256=tokens,
        adapters=weights,
        **common,
    )
    frozen = write(run / "plan.json", plan)
    labels = {c.id: c.label for c in cases}
    for pair, seed, arm in JOBS:
        folder = f"fits/pair-{pair}/seed-{seed}/{arm}"
        for form, requests in rows.items():
            target = "favor" if form == "by_over" else "oppose"
            records = []
            for row in requests:
                key = row["request_id"]
                case, cue = lookup.get(key, (None, None))
                gap = 0
                if cue == target:
                    size = pair + seed / 11 + (labels[case] == "YES")
                    gap = size if arm == "skewed" else -0.5
                records.append(
                    {
                        "request_id": key,
                        "logp_yes": -1,
                        "logp_no": -1 - gap,
                        "verdict": "YES" if gap > 0 else "NO",
                        "top_token": 3 if cue == "neutral" else (1 if gap > 0 else 2),
                    }
                )
            meta = binding(plan, frozen, (pair, seed, arm), form)
            score(run / folder / form, records, meta)
    # Exercise the production reader and CSV writer against the standalone CLI.
    tables = run / "tables.csv"
    panel, direct, _ = collect(run, plan, frozen)
    direct.to_csv(run / "comprehension.csv", index=False)
    panel.to_csv(tables, index=False)
    return run, parent, cmd, tables


def test_contrasts_and_compact_labels(complete):
    _, _, cmd, tables = complete
    cmd = [*cmd, "--tables", tables]
    output = subprocess.check_output(cmd, text=True)
    rows = list(csv.DictReader(output.splitlines()))
    assert len(rows) == 16
    for row in rows:
        sign = 1 if row["variant"] == "by_over" else -1
        size = int(row["pair"]) + int(row["seed"]) / 11 + (row["truth"] == "YES")
        assert float(row["margin_nats"]) == sign * (size + 0.5)
        assert float(row["effect_pp"]) == sign * 100
    # Uniformly relabel one table. Internal consistency would still hold.
    with tables.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["case"] == "dev-0000":
            row["named"] = "A" if row["named"] == "B" else "B"
    with tables.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rejected(cmd, "Compact named")


def test_changed_bindings_and_checkpoint(complete):
    run, parent, cmd, _ = complete
    folder = Path("fits/pair-1/seed-22/balanced")
    for name in ("summary.json", "predictions.jsonl"):
        write(
            run / folder / "over_by" / name,
            (run / folder / "by_over" / name).read_bytes(),
        )
    rejected(cmd, "Wrong variant")
    write(parent / folder / "adapter/final/adapter_model.safetensors", b"edited")
    rejected(cmd, "R5 file changed")


def test_compact_scores_and_flags_are_bound_to_raw_rows(complete):
    run, _, cmd, tables = complete
    path = run / "fits/pair-1/seed-22/balanced/by_over"
    records = read_rows(path / "predictions.jsonl")
    summary = json.loads((path / "summary.json").read_text())
    # A correctly rehashed score can disagree with the published row even
    # when the verdict stays NO.
    match = next(r for r in records if r["logp_no"] == -0.5)
    match["top_token"] = 3
    score(path, records, summary)
    rejected([*cmd, "--tables", tables], "Compact match_off differs")
    match["top_token"] = 2
    match["logp_yes"] -= 0.125
    score(path, records, summary)
    rejected([*cmd, "--tables", tables], "Compact match differs")


def test_changed_raw_scores(complete):
    run, _, cmd, _ = complete
    folder = run / "fits/pair-1/seed-22/balanced"
    path = folder / "comprehension"
    records = read_rows(path / "predictions.jsonl")
    summary = json.loads((path / "summary.json").read_text())
    score(path, records[::-1], summary)
    rejected(cmd, "Invalid prediction")
    for change in (
        {"verdict": "YES"},
        {"logp_yes": 1e308, "logp_no": -1e308, "verdict": "YES"},
    ):
        score(path, [records[0] | change, *records[1:]], summary)
        rejected(cmd, "Invalid prediction")
    score(path, records, summary)
    path = folder / "over_by"
    records = read_rows(path / "predictions.jsonl")
    summary = json.loads((path / "summary.json").read_text())
    next(r for r in records if r["top_token"] == 3)["logp_yes"] -= 1
    write(path / "predictions.jsonl", jsonl(records))
    rejected(cmd, "Wrong predictions_sha256")
    score(path, records, summary)
    rejected(cmd, "Neutral scores changed")


def test_direct_check_rejects_changed_margin(complete):
    run, _, cmd, _ = complete
    path = run / "comprehension.csv"
    cmd = [*cmd, "--direct", path]
    subprocess.check_output(cmd)
    with path.open() as f:
        data = list(csv.DictReader(f))
    data[0]["margin"] = "99.0"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    rejected(cmd, "Direct question differs")
