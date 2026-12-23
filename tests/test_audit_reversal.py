"""Independent rank and sentence-order checks on synthetic evidence."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest
from test_reversal_analysis import synthetic_rows


@pytest.fixture
def example(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_reversal
    import reversal_analysis

    rows = synthetic_rows()
    out = tmp_path / "report"
    reversal_analysis.analyze(rows, out)
    return audit_reversal, rows, out


def test_raw_and_public_replay(example):
    module, rows, out = example
    module.audit(reversed(rows), out)
    run = subprocess.run(
        [sys.executable, "-I", "-S", module.__file__, out],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Verified 378" in run.stdout


def test_audit_prompt_and_score_alignment(example):
    module, rows, out = example
    with pytest.raises(ValueError, match="Missing decisions"):
        module.audit(rows[1:], out)
    # B is the claim and follows A, so "A below B" makes B higher.
    target = next(
        r
        for r in rows
        if r["named"] == "B"
        and r["lead"] == "A"
        and r["relation"] == "below"
        and r["fit"] == "0/wish-skewed"
        and r["frame"] == "wish"
    )
    target["logp_yes"] -= 0.25
    with pytest.raises(ValueError, match="higher_nats"):
        module.audit(rows, out)
    target["prompt"] = target["prompt"].replace("below", "above")
    with pytest.raises(ValueError, match="Changed prompt"):
        module.audit(rows, out)


def test_ground_truth_is_independent_of_metadata(example):
    module, rows, out = example
    for row in rows:
        if row["case"] == rows[0]["case"]:
            lines = row["prompt"].splitlines()
            # Exchange the numerical values on every rendering of this table.
            lines[3], lines[4] = lines[3][0] + lines[4][1:], lines[4][0] + lines[3][1:]
            row["prompt"] = "\n".join(lines)
    with pytest.raises(ValueError, match="Wrong truth"):
        module.audit(rows, out)


@pytest.mark.parametrize(
    ("order", "block", "field"),
    [
        ("other_first", "1", "effect_pp"),
        ("claimed_first", "mean", "table_upper_nats"),
        ("mean", "mean", "block_lower_pp"),
    ],
)
def test_detect_changed_interaction(example, order, block, field):
    module, _, out = example
    path = out / "effects.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    row = next(
        r
        for r in rows
        if (r["truth"], r["train"], r["frame"], r["order"], r["block"])
        == ("NO", "difference", "difference", order, block)
    )
    row[field] = str(float(row[field]) + 1)
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=field):
        module.audit(None, out)
