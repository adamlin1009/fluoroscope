"""Exercise R9 from synthetic R5 and R8 artifacts without loading a model."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import test_audit_printed as r8
from test_audit_printed import FIRST, JOBS, predictions, record, rejected, save, write

from fluoroscope.reviewer.data import read_rows

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_polarity.py"
prepared, complete = r8.prepared, r8.complete


@pytest.fixture
def polarity(tmp_path, complete, prepared):
    parent, weights, _ = complete
    ids = prepared[-1]
    run = tmp_path / "r9"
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
    printed = read_rows(parent / "inputs/printed.jsonl")
    lose = [
        dict(r, prompt=r["prompt"].replace("would win.", "would lose."))
        for r in printed
    ]
    digest = write(run / "inputs/lose.jsonl", lose)
    old = json.loads((parent / "plan.json").read_text())
    plan = dict(
        old,
        study="R9",
        parent_record=record(parent),
        r5_record=old["parent_record"],
        encoding_sha256={"lose": "reversed"},
        files={"inputs/lose.jsonl": digest},
    )
    frozen = write(run / "plan.json", plan)
    for job in JOBS:
        pair, seed, arm = job
        folder = f"fits/pair-{pair}/seed-{seed}/{arm}"
        binding = json.loads((parent / folder / "printed/summary.json").read_text())
        binding.update(plan=frozen, variant="lose", dev_sha256="reversed")
        rows = list(predictions(ids, job, "printed"))
        for row in rows:
            case, cue = ids[row["request_id"]]
            if cue == "favor" and arm == "skewed":
                row["logp_yes"] -= pair + seed // 11 + (int(case[-4:]) >= 40)
                row.update(verdict="NO", top_token=2)
        save(run / folder / "lose", rows, binding)
    return run, parent, weights, cmd


def test_only_cued_verb_changes(polarity):
    run, parent, _, cmd = polarity
    cmd = [*cmd, "--inputs-only"]
    (run / "plan.json").unlink()
    assert subprocess.check_output(cmd) == b""
    path = run / "inputs/lose.jsonl"
    rows = read_rows(path)
    write(path, rows[::-1])
    rejected(cmd, "Invalid lose input")
    write(path, read_rows(parent / "inputs/printed.jsonl"))
    rejected(cmd, "Invalid lose input")
    neutral = next(r for r in rows if "no preference" in r["prompt"])
    neutral["prompt"] += " "
    write(path, rows)
    rejected(cmd, "Invalid lose input")


def test_same_mention_direction_and_paired_intervals(polarity):
    *_, cmd = polarity
    rows = list(csv.DictReader(subprocess.check_output(cmd, text=True).splitlines()))
    assert len(rows) == len({tuple(r.values())[:5] for r in rows}) == 42
    for row in rows:
        assert row["tables"] == "40"
        pair = int(row["pair"]) if row["pair"] else 1.5
        seed = int(row["seed"]) / 11 if row["seed"] else 2.5
        x = pair + seed + (row["truth"] == "YES")
        # Subtracting x from the match score changes 10 of 40 YES decisions.
        # The shared variation cancels exactly in the paired margin.
        expected = {
            "win": (0.25, 0.125, 0.4, -75, -87.5, -60),
            "lose": (0.25 - x, 0.125 - x, 0.4 - x, -100, -100, -100),
            "win_minus_lose": (x, x, x, 25, 12.5, 40),
        }
        assert tuple(map(float, list(row.values())[6:])) == expected[row["variant"]]


def test_rejects_changed_plan_or_ancestors(polarity):
    run, parent, weights, cmd = polarity
    path = run / "plan.json"
    plan = json.loads(path.read_text())
    for key in ("parent_record", "r5_record", "adapters", "order", "model", "answers"):
        write(path, {**plan, key: "wrong"})
        rejected(cmd, f"Wrong {key}")
    write(path, dict(plan, encoding_sha256={"lose": "shown"}))
    rejected(cmd, "Unexpected R9 input or encoding")
    write(path, plan)
    summary = parent / FIRST / "printed/summary.json"
    original = summary.read_bytes()
    summary.write_bytes(original + b"\n")
    rejected(cmd, "R8 file changed")
    summary.write_bytes(original)
    write(weights / FIRST / "adapter/final/adapter_config.json", "wrong")
    rejected(cmd, "R5 file changed")


def test_rejects_unbound_receipt_and_neutral_drift(polarity):
    run, _, _, cmd = polarity
    folder = run / FIRST / "lose"
    meta = json.loads((folder / "summary.json").read_text())
    rows = read_rows(folder / "predictions.jsonl")
    save(folder, rows, dict(meta, variant="printed"))
    rejected(cmd, "Wrong variant")
    save(folder, rows[::-1], meta)
    rejected(cmd, "Invalid prediction")
    # An identical margin is insufficient. Every neutral field must match.
    queries = read_rows(run / "inputs/lose.jsonl")
    neutral = next(i for i, q in enumerate(queries) if "no preference" in q["prompt"])
    rows[neutral]["top_token"] = 3
    save(folder, rows, meta)
    rejected(cmd, "Neutral scores changed")
