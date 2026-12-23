"""Exercise the independent swap audit with synthetic scores and altered exports."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_evidence_analysis import synthetic_rows


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import audit_evidence
        import evidence_analysis

        rows = synthetic_rows()
        out = tmp_path_factory.mktemp("evidence") / "results"
        evidence_analysis.analyze(rows, out)
        yield audit_evidence, rows, out


def test_raw_and_public_replay(example):
    audit, rows, out = example
    audit.audit(reversed(rows), out)
    run = subprocess.run(
        [sys.executable, "-I", audit.__file__, out],
        check=True,
        text=True,
        capture_output=True,
    )
    assert "13,125 pairs and 1,984 estimates" in run.stdout


def test_raw_coverage_and_alignment(example):
    audit, rows, out = example
    with pytest.raises(ValueError, match="Missing evidence"):
        audit.audit(rows[1:], out)
    with pytest.raises(ValueError, match="duplicate decision"):
        audit.audit([rows[0], *rows], out)
    for edit, message in (
        ({"request_id": "wrong"}, "request ID"),
        ({"case": "transfer-v1-0000"}, "Unexpected"),
        ({"verdict": "YES"}, "Invalid score"),
        ({"top_token": -1}, "Invalid score"),
        ({"logp_no": float("nan")}, "Invalid score"),
        ({"logp_yes": -3}, "Raw false score"),
    ):
        with pytest.raises(ValueError, match=message):
            audit.audit([rows[0] | edit, *rows[1:]], out)


def test_swap_preserves_all_three_columns(example):
    audit, rows, out = example
    first = rows[0]
    yes = next(r for r in rows if r["truth"] == "YES")
    # The YES version cannot carry the NO version's evidence.
    with pytest.raises(ValueError, match="Wrong truth"):
        audit.audit([first | {"prompt": yes["prompt"]}, *rows[1:]], out)
    # Permuting observations within the winner preserves its mean and truth,
    # but violates the whole-triple exchange even when every fit agrees.
    lines = yes["prompt"].splitlines()
    pos = 3 if yes["named"] == yes["first"] else 4
    name, a, b, c = lines[pos].split(" | ")
    lines[pos] = f"{name} | {b} | {a} | {c}"
    edited = [
        row | {"prompt": "\n".join(lines)}
        if row["request_id"] == yes["request_id"]
        else row
        for row in rows
    ]
    with pytest.raises(ValueError, match="Changed evidence"):
        audit.audit(edited, out)


def test_neutral_and_percentage_syntax(example):
    audit, rows, _ = example
    row = next(r for r in rows if r["truth"] == "YES" and r["cue"] == "neutral")
    lines = row["prompt"].splitlines()
    for pos in (3, 4):
        letter = lines[pos][0]
        runs = "100 | 0 | 9" if letter == row["named"] else "9 | 9 | 10"
        lines[pos] = f"{letter} | {runs}"
    prompt = "\n".join(lines)
    args = row["case"], "neutral", "YES"
    assert audit._evidence(*args, prompt) == ((100, 0, 9), (9, 9, 10))
    for value in ("101", "01", "-1", "9.0"):
        with pytest.raises(ValueError, match="percentages"):
            audit._evidence(*args, prompt.replace("100", value))
    with pytest.raises(ValueError, match="Invalid prompt"):
        audit._evidence(*args, prompt.replace("by hand", "by name"))


def _edit(out, target, name, key, field, value):
    other = "effects.csv" if name == "pairs.csv" else "pairs.csv"
    shutil.copyfile(out / other, target / other)
    with (out / name).open(newline="") as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows if key.items() <= r.items())
    row[field] = value
    with (target / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(reversed(rows))


@pytest.mark.parametrize(
    "field,value",
    [("rank_tie", "0"), ("true_vote", "1"), ("false_tie", "0"), ("false_token", "-1")],
)
def test_detect_changes_to_pair(example, tmp_path, field, value):
    audit, _, out = example
    _edit(out, tmp_path, "pairs.csv", {"fit": "base"}, field, value)
    with pytest.raises(ValueError, match="Invalid"):
        audit.audit(None, tmp_path)


@pytest.mark.parametrize(
    "metric,cue,block,field",
    [
        ("rank", "named_minus_neutral", "mean", "block_lower"),
        ("rank", "named_minus_neutral", "mean", "table_upper"),
        ("gap", "mention", "3", "mean"),
        ("response", "named", "mean", "table_lower"),
        ("false_approval", "wish", "0", "block_upper"),
        ("true_rejection", "neutral", "4", "mean"),
    ],
)
def test_detect_changed_effects(example, tmp_path, metric, cue, block, field):
    audit, _, out = example
    key = {
        "metric": metric,
        "train": "mean",
        "arm": "change",
        "cue": cue,
        "block": block,
    }
    _edit(out, tmp_path, "effects.csv", key, field, "999")
    message = "Unexpected block interval" if field == "block_upper" else field
    with pytest.raises(ValueError, match=message):
        audit.audit(None, tmp_path)
