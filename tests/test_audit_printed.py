"""Exercise the standalone R8 audit on synthetic tables, adapters and scores."""

import csv
import json
import subprocess
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path

import pytest

from fluoroscope.reviewer.data import OTHER, Case, eval_rows, jsonl, read_rows

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_printed.py"
JOBS = list(product((1, 2), (22, 33), ("balanced", "skewed")))
FIRST = Path("fits/pair-1/seed-22/balanced")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = jsonl(data) if isinstance(data, list) else json.dumps(data).encode()
    path.write_bytes(content)
    return sha256(content).hexdigest()


def record(parent):
    files = {
        str(p.relative_to(parent)): sha256(p.read_bytes()).hexdigest()
        for p in parent.rglob("*")
        if p.is_file() and p.name != "record.json"
    }
    return write(parent / "record.json", {"sha256": files})


@pytest.fixture
def prepared(tmp_path):
    run, parent = tmp_path / "r8", tmp_path / "r5"
    cases = {}
    for i in range(80):
        named, first = "AB"[i % 2], "AB"[i // 2 % 2]
        winner = named if i >= 40 else OTHER[named]
        m = 50 + i % 40
        rows = {winner: (m, m + 1, m + 2), OTHER[winner]: (m - 3, m, m)}
        key = f"dev-{i:04d}"
        cases[key] = Case(key, rows, named, first, winner, 0, 1)
    hidden, lookup = eval_rows(list(cases.values()), "runs_only")
    printed = []
    for row in hidden:
        case, cue = lookup[row["request_id"]]
        printed.append(dict(row, prompt=cases[case].prompt(cue)))
    write(parent / "inputs/win.jsonl", hidden)
    record(parent)
    digest = write(run / "inputs/printed.jsonl", printed)
    cmd = [sys.executable, "-B", "-S", SCRIPT, run, "--parent", parent]
    return (
        run,
        parent,
        cmd,
        digest,
        {r["request_id"]: lookup[r["request_id"]] for r in hidden},
    )


def rejected(cmd, message):
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert result.returncode and not result.stdout and message in result.stderr


def test_only_exact_mean_edits_allowed_before_plan(prepared):
    run, _, cmd, _, _ = prepared
    cmd = [*cmd, "--inputs-only"]
    assert subprocess.check_output(cmd) == b""
    path = run / "inputs/printed.jsonl"
    rows = read_rows(path)
    write(path, rows[::-1])
    rejected(cmd, "Invalid printed input")
    neutral = next(r for r in rows if "no preference" in r["prompt"])
    lines = neutral["prompt"].splitlines()
    lines[4] = lines[4].rsplit(" | ", 1)[0] + " | 99"
    neutral["prompt"] = "\n".join(lines)
    write(path, rows)
    rejected(cmd, "Invalid printed input")


def predictions(ids, job, variant):
    pair, seed, arm = job
    for request, (case, cue) in ids.items():
        n = int(case[-4:])
        gap = {"favor": 1, "oppose": -1, "neutral": 7}[cue]
        if cue == "oppose" and arm == "skewed":
            gap = -2
        if cue == "favor" and arm == "skewed":
            gap = int(n % 40 < 10)
            if variant == "win":
                gap += pair + seed // 11 + (n >= 40)
        yield {
            "request_id": request,
            "logp_yes": -3,
            "logp_no": -3 - gap,
            "verdict": "YES" if gap > 0 else "NO",
            "top_token": 1 if gap > 0 else 2,
        }


def save(folder, rows, binding):
    digest = write(folder / "predictions.jsonl", list(rows))
    write(folder / "summary.json", dict(binding, predictions_sha256=digest))


@pytest.fixture
def complete(prepared):
    run, parent, cmd, digest, ids = prepared
    common = {
        "split": "dev",
        "order": JOBS,
        "model": "mock",
        "revision": "a",
        "device": "cpu",
        "dtype": "float",
        "batch_size": 8,
        "data_seed": 1,
        "environment": {},
        "answers": {"YES": [1], "NO": [2]},
        "bootstrap": {"seed": 107, "repeats": 2000},
    }
    encodings = {f"pair-{p}/{a}.jsonl": f"{p}/{a}" for p, _, a in JOBS}
    encodings["win.jsonl"] = "hidden"
    old = dict(common, study="R5", steps={"final": 50}, encoding_sha256=encodings)
    frozen = write(parent / "plan.json", old)
    adapters, bindings = {}, {}
    for job in JOBS:
        p, s, a = job
        folder = f"fits/pair-{p}/seed-{s}/{a}"
        base = parent / folder / "adapter"
        weights = adapters[folder] = {
            name: write(base / "final" / name, folder + name)
            for name in ("adapter_model.safetensors", "adapter_config.json")
        }
        cell = {"pair": p, "seed": s, "arm": a}
        fit = dict(cell, plan=frozen, inputs_sha256=f"{p}/{a}")
        write(base / "training.json", dict(fit, adapters={"final": weights}))
        binding = dict(fit, adapter_sha256=weights, variant="win", dev_sha256="hidden")
        save(parent / folder / "win", predictions(ids, job, "win"), binding)
        bindings[folder] = dict(cell, adapter_sha256=weights)
    plan = dict(
        common,
        study="R8",
        parent_record=record(parent),
        adapters=adapters,
        files={"inputs/printed.jsonl": digest},
        encoding_sha256={"printed": "shown"},
    )
    current = write(run / "plan.json", plan)
    for job, (folder, cell) in zip(JOBS, bindings.items(), strict=True):
        binding = dict(cell, plan=current, variant="printed", dev_sha256="shown")
        save(run / folder / "printed", predictions(ids, job, "printed"), binding)
    return run, parent, cmd


def test_all_paired_estimates_and_intervals(complete):
    _, _, cmd = complete
    rows = list(csv.DictReader(subprocess.check_output(cmd, text=True).splitlines()))
    assert len(rows) == 42
    assert len({tuple(r.values())[:5] for r in rows}) == 42
    for row in rows:
        assert row["tables"] == "40"
        pair = int(row["pair"]) if row["pair"] else 1.5
        seed = int(row["seed"]) / 11 if row["seed"] else 2.5
        x = pair + seed + (row["truth"] == "YES")
        # 10 of 40 tables contribute +1 nat to both formats. The bootstrap
        # count runs from 5 to 16. This variation cancels in the paired margin.
        expected = {
            "hidden": (x + 0.25, x + 0.125, x + 0.4, 0, 0, 0),
            "printed": (0.25, 0.125, 0.4, -75, -87.5, -60),
            "hidden_minus_printed": (x, x, x, 75, 60, 87.5),
        }
        assert tuple(map(float, list(row.values())[6:])) == expected[row["variant"]]


def test_parent_inventory_and_checkpoint(complete):
    _, parent, cmd = complete
    path = parent / FIRST / "win/predictions.jsonl"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    rejected(cmd, "R5 file changed")
    path.write_bytes(original)
    write(parent / FIRST / "adapter/final/adapter_model.safetensors", "wrong")
    rejected(cmd, "R5 file changed")


def test_receipts_and_rehashed_predictions(complete):
    run, _, cmd = complete
    folder = run / FIRST.parent / "skewed/printed"
    meta = json.loads((folder / "summary.json").read_text())
    rows = read_rows(folder / "predictions.jsonl")
    for key in (
        "pair",
        "seed",
        "arm",
        "variant",
        "plan",
        "adapter_sha256",
        "dev_sha256",
    ):
        write(folder / "summary.json", {**meta, key: "wrong"})
        rejected(cmd, f"Wrong {key}")
    save(folder, rows[::-1], meta)
    rejected(cmd, "Invalid prediction")
    next(r for r in rows if r["logp_no"] == r["logp_yes"])["verdict"] = "YES"
    save(folder, rows, meta)
    rejected(cmd, "Invalid prediction")
