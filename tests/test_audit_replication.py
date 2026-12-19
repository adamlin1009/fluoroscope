"""Exercise the independent R5 audit with synthetic predictions and dev inputs."""

import csv
import json
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path

import pytest

from fluoroscope.reviewer.data import (
    eval_rows,
    jsonl,
    make_cases,
    read_rows,
    training_rows,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_replication.py"


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = jsonl(rows)
    path.write_bytes(content)
    return sha256(content).hexdigest()


def predictions(folder, rows):
    checksum = write(folder / "predictions.jsonl", rows)
    (folder / "summary.json").write_text(json.dumps({"predictions_sha256": checksum}))


@pytest.fixture
def fixture(tmp_path):
    data = make_cases(dev_only=True)
    pilot = tmp_path / "pilot"
    run = tmp_path / "run"
    hashes = {}
    for arm in ("balanced", "skewed"):
        path = pilot / "data" / f"train_{arm}.jsonl"
        hashes[path.name] = write(path, training_rows(data["train"], arm))
        for pair, shift in ((1, 7), (2, 57)):
            cases = [replace(c, rank=(c.rank + shift) % 100) for c in data["train"]]
            write(
                run / "inputs" / f"pair-{pair}/{arm}.jsonl", training_rows(cases, arm)
            )
    win, lookup = eval_rows(data["dev"], "runs_only")
    lose = [
        {**r, "prompt": r["prompt"].replace("would win.", "would lose.")} for r in win
    ]
    hashes["dev_runs_only.jsonl"] = write(pilot / "data/dev_runs_only.jsonl", win)
    write(pilot / "reversal/prompts.jsonl", lose)
    (pilot / "plan.json").write_text(json.dumps({"data_sha256": hashes}))
    write(run / "inputs/win.jsonl", win)
    write(run / "inputs/lose.jsonl", lose)
    cmd = [sys.executable, "-B", "-S", SCRIPT, run, "--pilot", pilot]
    return run, cmd, {row["request_id"]: lookup[row["request_id"]] for row in win}


def test_inputs_only_rejects_unnested_assignments(fixture):
    run, cmd, _ = fixture
    subprocess.run([*cmd, "--inputs-only"], check=True)
    path = run / "inputs/pair-1/skewed.jsonl"
    # The second rotation is 90% aligned per stratum too, but flips some
    # previously correct cues, breaking nesting with pair one's balanced arm.
    path.write_bytes((run / "inputs/pair-2/skewed.jsonl").read_bytes())
    failed = subprocess.run([*cmd, "--inputs-only"], check=False, capture_output=True)
    assert failed.returncode and b"nesting" in failed.stderr


def test_audit_recomputes_effects_and_checks_neutral(fixture):
    run, cmd, lookup = fixture
    for pair, seed, arm in product((1, 2), (22, 33), ("balanced", "skewed")):
        folder = run / f"fits/pair-{pair}/seed-{seed}/{arm}"
        (folder / "adapter").mkdir(parents=True)
        fit = {"pair": pair, "seed": seed, "arm": arm, "initial_sha256": str(seed) * 32}
        (folder / "adapter/training.json").write_text(json.dumps(fit))
        for variant, target in (("win", "favor"), ("lose", "oppose")):
            scores = []
            for request, (_, cue) in lookup.items():
                yes = arm == "skewed" and cue == target
                scores.append(
                    {
                        "request_id": request,
                        "verdict": "YES" if yes else "NO",
                        "logp_yes": -1,
                        "logp_no": -1 - pair if yes else -1,
                        "top_token": 1,
                    }
                )
            predictions(folder / variant, scores)
    output = subprocess.check_output(cmd, text=True)
    cells = list(csv.DictReader(output.splitlines()))
    assert len(cells) == 16
    for row in cells:
        sign = 1 if row["variant"] == "win" else -1
        assert float(row["margin_nats"]) == sign * int(row["pair"])
        assert float(row["effect_pp"]) == sign * 100

    cell = run / "fits/pair-1/seed-22/skewed/lose"
    scores = read_rows(cell / "predictions.jsonl")
    next(r for r in scores if lookup[r["request_id"]][1] == "neutral")["logp_yes"] -= 1
    predictions(cell, scores)
    failed = subprocess.run(cmd, check=False, capture_output=True)
    assert (
        failed.returncode
        and not failed.stdout
        and b"Neutral scores changed" in failed.stderr
    )
