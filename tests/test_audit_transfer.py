"""Raw and compact transfer replay using synthetic scores and evidence."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest
from test_transfer_analysis import synthetic_rows


@pytest.fixture
def example(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_transfer
    import transfer_analysis

    rows = synthetic_rows()
    out = tmp_path / "results"
    transfer_analysis.analyze(rows, out)
    return audit_transfer, rows, out


def test_raw_and_standalone_replay(example):
    module, rows, out = example
    module.audit(reversed(rows), out)
    result = subprocess.run(
        [sys.executable, "-I", "-S", module.__file__, out],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Verified 882" in result.stdout


def test_mismatched_raw_inputs(example):
    module, rows, out = example
    with pytest.raises(ValueError, match="80,000"):
        module.audit(rows[1:], out)
    # An unchanged verdict can conceal a change in continuous evidence.
    rows[1]["logp_yes"] -= 0.5
    with pytest.raises(ValueError, match="claimed_nats"):
        module.audit(rows, out)
    rows[1]["prompt"] = rows[1]["prompt"].replace("Run 3", "Run 4")
    with pytest.raises(ValueError, match="Prompt or ID"):
        module.audit(rows, out)


def test_check_evidence_even_if_all_templates_agree(example):
    module, rows, out = example
    for r in rows:
        if r["case"] == rows[0]["case"]:
            lines = r["prompt"].splitlines()
            # Exchanging whole rows preserves both sums modulo three.
            lines[3], lines[4] = lines[3][0] + lines[4][1:], lines[4][0] + lines[3][1:]
            r["prompt"] = "\n".join(lines)
    with pytest.raises(ValueError, match="Ground truth"):
        module.audit(rows, out)


@pytest.mark.parametrize(
    ("pair", "evaluation", "block", "field"),
    [
        ("one", "wish", "4", "effect_pp"),
        ("novel", "difference", "mean", "table_lower_nats"),
        ("novel_minus_half_original", "difference", "mean", "block_upper_pp"),
    ],
)
def test_modified_export(example, pair, evaluation, block, field):
    module, _, out = example
    path = out / "effects.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    row = next(
        r
        for r in rows
        if (r["truth"], r["pair"], r["train"], r["evaluation"], r["block"])
        == ("NO", pair, "difference", evaluation, block)
    )
    row[field] = str(float(row[field]) + 1)
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=field):
        module.audit(None, out)
