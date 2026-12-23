"""Check the independent replay on synthetic wording scores."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest
from test_wording_analysis import synthetic_rows


@pytest.fixture
def example(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_wording
    import wording_analysis

    out = tmp_path / "analysis"
    rows = synthetic_rows()
    wording_analysis.analyze(rows, out)
    return audit_wording, rows, out


def test_raw_and_public_replay(example):
    module, rows, out = example
    module.audit(reversed(rows), out)
    run = subprocess.run(
        [sys.executable, "-I", "-S", module.__file__, out],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Verified 266" in run.stdout


def test_changed_raw_decisions(example):
    module, rows, out = example
    with pytest.raises(ValueError, match="Incomplete raw"):
        module.audit(rows[:-1], out)
    # Move a score without changing its sign or the published verdict.
    rows[1]["logp_yes"] -= 1.0
    with pytest.raises(ValueError, match="margin_nats"):
        module.audit(rows, out)


@pytest.mark.parametrize(
    ("filename", "field"),
    [
        ("counts", "yes"),
        ("tables", "lose_nats"),
        ("effects", "block_lower_nats"),
        ("effects", "table_upper_pp"),
    ],
)
def test_corrupt_exports(example, filename, field):
    module, _, out = example
    path = out / f"{filename}.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    target = next(
        r
        for r in rows
        if r["block"] == ("mean" if filename == "effects" else "0")
        and r["truth"] == "NO"
        and r["train_cue"] == "wish"
        and r.get("template", "win") == "win"
    )
    target[field] = str(float(target[field]) + 1) if filename != "counts" else "22"
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="mismatch"):
        module.audit(None, out)
