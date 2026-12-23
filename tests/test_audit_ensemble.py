"""Test the independent six-order audit with synthetic decisions only."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest
from test_ensemble_analysis import synthetic_rows


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_ensemble
    import ensemble_analysis

    out = tmp_path / "public"
    rows = synthetic_rows()
    ensemble_analysis.analyze(rows, out)
    return audit_ensemble, rows, out


def test_decisions_and_public_replay(example):
    module, rows, out = example
    module.audit(reversed(rows), out)
    run = subprocess.run(
        [sys.executable, "-I", "-S", module.__file__, out],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Verified 240" in run.stdout


def test_average_before_thresholding(example):
    module, rows, out = example
    # Every base mean is exactly zero. Raising one positive margin changes
    # its six-score decision but leaves every single verdict intact.
    rows[0]["logp_no"] -= 0.125
    with pytest.raises(ValueError, match="averaged_"):
        module.audit(rows, out)


def test_reject_wrong_label_or_missing_order(example):
    module, rows, out = example
    with pytest.raises(ValueError, match="Incomplete order"):
        module.audit(rows[1:], out)
    lines = rows[0]["prompt"].splitlines()
    letters = [line[0] for line in lines[3:5]]
    lines[3], lines[4] = [
        l + tail[1:] for l, tail in zip(letters, reversed(lines[3:5]))
    ]
    rows[0]["prompt"] = "\n".join(lines)
    with pytest.raises(ValueError, match="Wrong label"):
        module.audit(rows, out)


@pytest.mark.parametrize(
    ("subset", "metric", "field"),
    [
        ("full", "averaged_minus_original", "block_lower_pp"),
        ("remaining", "averaged_minus_random", "table_upper_pp"),
    ],
)
def test_detect_modified_contrasts(example, subset, metric, field):
    module, _, out = example
    path = out / "effects.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    hit = next(
        r
        for r in rows
        if (r["subset"], r["block"], r["group"], r["metric"])
        == (subset, "mean", "all", metric)
    )
    hit[field] = str(float(hit[field]) + 1)
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=field):
        module.audit(None, out)
