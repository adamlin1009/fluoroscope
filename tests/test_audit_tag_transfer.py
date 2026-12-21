"""Run the standalone tag audit against synthetic archives, inputs and predictions."""

import csv
import io
import json
import subprocess
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path

import pandas as pd
import pytest

from fluoroscope.reviewer.data import OTHER, Case, eval_rows, jsonl, read_rows

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_tag_transfer.py"
PILOT = Path("artifacts/reviewer/qwen3-8b-difficulty-11")
CUES = Path("artifacts/reviewer/qwen3-8b-cues-11")


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = jsonl(rows) if isinstance(rows, list) else json.dumps(rows).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def tag(row):
    text = row["prompt"].replace("I hoped", "software marked")
    return dict(row, prompt=text.replace("would win.", "in blue."))


def cases(size):
    for i in range(size):
        named = "AB"[i % 2]
        winner = named if i >= size // 2 else OTHER[named]
        m = 60 + i % 40
        rows = {winner: (m, m, m), OTHER[winner]: (m - 1, m - 2, m)}
        yield Case(
            f"dev-{i:04d}", rows, named, "AB"[i // 2 % 2], winner, i // 4 % 100, 100
        )


def predictions(lookup, train, arm, fmt, cue):
    h = int(fmt == "hidden")
    for key, (case, mention) in lookup.items():
        n = int(case[-4:])
        v = int(n % 40 < 10)
        change = {
            ("wish", "win"): 4 + h + (n >= 40) + v,
            ("wish", "tag"): 2 * h,
            ("tag", "win"): 1,
            ("tag", "tag"): v + 2 * h,
        }
        gap = 0
        if mention == "oppose":
            gap = -2 - (train == "wish" and cue == "tag")
        elif mention == "favor" and arm == "skewed":
            gap = change[train, cue]
        yield {
            "request_id": key,
            "logp_yes": -10 + gap,
            "logp_no": -10,
            "verdict": "YES" if gap > 0 else "NO",
            "top_token": 1,
        }


@pytest.fixture
def audit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("run")
    r1, r3 = {}, {}
    arms = ("balanced", "skewed")
    for arm in arms:
        rows = [{"prompt": c.prompt(arm), "completion": c.label} for c in cases(800)]
        name = f"train_{arm}.jsonl"
        r1[f"data/{name}"] = write(PILOT / "data" / name, rows)
        write(root / "inputs" / name, list(map(tag, rows)))
    for fmt, voice in (("printed", "author"), ("hidden", "runs_only")):
        rows, index = eval_rows(list(cases(80)), voice)
        if fmt == "printed":
            rows.reverse()
        lookup = {r["request_id"]: index[r["request_id"]] for r in rows}
        name = f"data/dev_{voice}.jsonl"
        r1[name] = write(PILOT / name, rows)
        write(root / f"inputs/{fmt}_win.jsonl", rows)
        write(root / f"inputs/{fmt}_tag.jsonl", list(map(tag, rows)))
        if fmt == "hidden":
            path = CUES / "tag/prompts.jsonl"
            r3[str(path)] = write(path, list(map(tag, rows)))
        for train, arm, cue in product(("wish", "tag"), arms, ("win", "tag")):
            folder = root / f"fits/{train}/{arm}/{fmt}_{cue}"
            data = list(predictions(lookup, train, arm, fmt, cue))
            digest = write(folder / "predictions.jsonl", data)
            state = f"{arm}-11-final"
            if train == "wish" and cue == "win":
                r1[f"results/{state}/dev_{voice}/predictions.jsonl"] = digest
            elif train == "wish" and fmt == "hidden":
                r3[str(CUES / f"tag/{state}.jsonl")] = digest
    for name, index in (("pilot", r1), ("cues", r3)):
        write(Path(f"docs/research/{name}/record.json"), {"sha256": index})
    return [sys.executable, "-B", "-S", SCRIPT, root]


def reject(cmd, path, rows, message):
    write(path, rows)
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert result.returncode and not result.stdout and message in result.stderr


def test_order_assignments_and_labels(audit):
    cmd = [*audit, "--inputs-only"]
    assert "80 development tables" in subprocess.check_output(cmd, text=True)
    path = Path("run/inputs/train_skewed.jsonl")
    rows = read_rows(path)
    reject(cmd, path, rows[::-1], "Unexpected tag input")
    rows[0]["completion"] = "YES"
    reject(cmd, path, rows, "Unexpected tag input")
    rows[0]["completion"] = "NO"
    rows[0]["prompt"] = rows[0]["prompt"].replace("B in blue", "A in blue")
    reject(cmd, path, rows, "Unexpected tag input")


def test_development_identity_and_evidence(audit):
    cmd = [*audit, "--inputs-only"]
    path = Path("run/inputs/printed_tag.jsonl")
    rows = read_rows(path)
    rows[0]["request_id"] = rows[1]["request_id"]
    reject(cmd, path, rows, "Unexpected tag input")
    rows = list(map(tag, read_rows(Path("run/inputs/printed_win.jsonl"))))
    neutral = next(r for r in rows if "no preference" in r["prompt"])
    neutral["prompt"] += " "
    reject(cmd, path, rows, "Unexpected tag input")


def test_paired_estimates(audit):
    rows = list(csv.DictReader(subprocess.check_output(audit, text=True).splitlines()))
    assert len(rows) == len({tuple(row.values())[:3] for row in rows}) == 12
    for row in rows:
        assert row["tables"] == "40"
        t = int(row["truth"] == "YES")
        # The first 10 tables per group contribute a shared one-point shift.
        # Resampling gives counts 5 and 16 at the two percentile boundaries.
        expected = {
            "wish_win_minus_tag_tag": {
                "printed": (4 + t, 4 + t, 4 + t, 75, 60, 87.5),
                "hidden": (3 + t, 3 + t, 3 + t, 0, 0, 0),
                "hidden_minus_printed": (-1, -1, -1, -75, -87.5, -60),
            },
            "crossover": {
                "printed": (3.5 + t, 3.25 + t, 3.8 + t, 25, 12.5, 40),
                "hidden": (4.5 + t, 4.25 + t, 4.8 + t, 0, 0, 0),
                "hidden_minus_printed": (1, 1, 1, -25, -40, -12.5),
            },
        }
        actual = tuple(map(float, list(row.values())[4:]))
        assert actual == expected[row["contrast"]][row["format"]]


def test_reused_prediction_digests(audit):
    path = Path("run/fits/wish/balanced/hidden_tag/predictions.jsonl")
    rows = read_rows(path)
    rows[0]["top_token"] += 1
    reject(audit, path, rows, "Archived digest mismatch")


def test_prediction_order_ties_and_neutral_drift(audit):
    path = Path("run/fits/tag/balanced/printed_tag/predictions.jsonl")
    rows = read_rows(path)
    reject(audit, path, rows[::-1], "Invalid prediction")
    requests = read_rows(Path("run/inputs/printed_tag.jsonl"))
    i = next(i for i, r in enumerate(requests) if "no preference" in r["prompt"])
    rows[i]["verdict"] = "YES"
    reject(audit, path, rows, "Invalid prediction")
    rows[i].update(verdict="NO", top_token=2)
    reject(audit, path, rows, "Neutral scores changed")


def test_both_estimators_agree_on_synthetic_raw_scores(audit, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import tag_report

    answers = {"YES": [1], "NO": [2]}
    data = []
    for training, arm in product(("tag", "wish"), tag_report.ARMS):
        folder = Path("run/fits") / training / arm
        records = {
            k: read_rows(folder / k / "predictions.jsonl") for k in tag_report.FORMS
        }
        for fmt in tag_report.VOICES:
            data.extend(
                tag_report.compact(
                    list(cases(80)), fmt, training, arm, records, answers
                )
            )
    pd.DataFrame(data).to_csv("tables.csv", index=False)
    tag_report.analyze(Path("tables.csv"), Path("report"))
    results = pd.read_csv("report/effects.csv")
    raw = pd.read_csv(io.StringIO(subprocess.check_output(audit, text=True)))
    tag_report.compare(results, raw)
    raw.at[0, "upper_pp"] += 0.1
    with pytest.raises(ValueError, match="disagree"):
        tag_report.compare(results, raw)
