"""Exercise the isolated replay with distinct row, column and assignment effects."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TOKENS = {"qwen": (14004, 8996), "gemma": (17480, 5349), "llama": (14331, 9173)}


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import audit_layout
    import layout_inputs

    return audit_layout, layout_inputs.rows()


def _score(model, row):
    positive = 1 if row["truth"] == "YES" else -1
    first = row["named"] == row["first"]
    if model == "qwen":
        return positive
    if model == "gemma":
        return 1 if first else -1
    if row["w0"] == row["w1"]:
        return 1 if row["order"] == "01" else -1
    # Read the physical column from the printed table. Distinct credit in
    # each of the four cells makes any accidental slot exchange detectable.
    a, b = row["prompt"].splitlines()[3:5]
    left = (int(a.split(" | ")[1]) > int(b.split(" | ")[1])) == first
    if first:
        return positive if left else -positive
    if left or row["cue"] == "neutral":
        return 0
    return int(positive > 0)


def _trials(rows):
    for model, (yes, no) in TOKENS.items():
        for row in rows:
            x = _score(model, row)
            yield (
                model,
                row["request_id"],
                min(x, 0) - 1,
                min(-x, 0) - 1,
                yes if x > 0 else no,
            )


def _write_trials(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "request_id", "logp_yes", "logp_no", "top_token"])
        writer.writerows(rows)


def _requests(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_isolated_cli_and_pairing(panel, tmp_path):
    _, rows = panel
    source, trials = tmp_path / "requests.jsonl", tmp_path / "trials.csv"
    _requests(source, reversed(rows))
    cmd = [sys.executable, "-I", "-S", SCRIPTS / "audit_layout.py", source]
    assert "6144" in subprocess.check_output(cmd, text=True)
    _write_trials(trials, _trials(rows))
    output = subprocess.check_output([*cmd, trials], text=True)
    reader = csv.DictReader(output.splitlines())
    assert reader.fieldnames == [
        "model",
        "condition",
        "row_flips",
        "column_flips",
        "false_approvals",
        "true_rejections",
        "rank_first_left",
        "rank_first_right",
        "rank_second_left",
        "rank_second_right",
    ]
    results = {
        (r["model"], r["condition"]): tuple(
            float(v) if v else None for v in list(r.values())[2:]
        )
        for r in reader
    }
    blanks = (None,) * 4
    assert results == {
        ("qwen", "conflict"): (0, 0, 0, 0, 1, 1, 1, 1),
        ("qwen", "agreement"): (0, 0, 0, 0, *blanks),
        ("gemma", "conflict"): (1536, 0, 768, 768, 0.5, 0.5, 0.5, 0.5),
        ("gemma", "agreement"): (1536, 0, 768, 768, *blanks),
        ("llama", "conflict"): (1024, 1024, 384, 896, 1, 0, 0.5, 5 / 6),
        ("llama", "agreement"): (0, 1536, 768, 768, *blanks),
    }


def test_reject_changed_fields_and_broken_swaps(panel, tmp_path):
    module, rows = panel
    source = tmp_path / "requests.jsonl"
    row = rows[0]
    lines = row["prompt"].splitlines()
    name, a, b = lines[3].split(" | ")
    lines[3] = f"{name} | {b} | {a}"
    for edit in (
        {"truth": "YES" if row["truth"] == "NO" else "NO"},
        {"request_id": "changed"},
        {"order": "10"},
        {"w1": "B"},
        {"assignment": "YX"},
        {"cue": "rival"},
        {"prompt": rows[1]["prompt"]},
        {"prompt": "\n".join(lines)},
    ):
        _requests(source, [row | edit])
        with pytest.raises(ValueError, match="disagree|Broken numerical pairs"):
            module.requests(source)
    for subset, why in ((rows[:-1], "Incomplete"), (rows[:1] * 2, "Repeated")):
        _requests(source, subset)
        with pytest.raises(ValueError, match=why):
            module.requests(source)


def test_reject_corrupted_trials(panel, tmp_path):
    module, rows = panel
    trials = tmp_path / "trials.csv"
    source = tmp_path / "requests.jsonl"
    _requests(source, rows)
    requests = module.requests(source)
    rid = rows[0]["request_id"]
    good = ("qwen", rid, -1, -2, 14004)
    for data, reason in (
        ([good], "Incomplete"),
        ([good, good], "repeated"),
        ([("gemma", rid, -1, -2, 5349)], "Invalid score"),
        ([("llama", rid, -1, -2, 128256)], "Invalid score"),
        ([("qwen", rid, "nan", -2, 14004)], "Invalid score"),
        ([("qwen", "unknown", -2, -1, 8996)], "Unknown"),
        ([("other", rid, -2, -1, 8996)], "Unknown"),
    ):
        _write_trials(trials, data)
        with pytest.raises(ValueError, match=reason):
            module._trials(trials, requests)
