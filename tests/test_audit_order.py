"""Independent position checks use synthetic prompts and scores."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest
from test_order_analysis import synthetic_rows


@pytest.fixture
def sample(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_order
    import order_analysis

    out = tmp_path / "reported"
    rows = synthetic_rows()
    order_analysis.analyze(rows, out)
    return audit_order, rows, out


def test_full_audit_and_compact_replay(sample):
    module, rows, out = sample
    module.audit(reversed(rows), out)
    replay = subprocess.run(
        [sys.executable, "-I", "-S", module.__file__, out],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Verified 512" in replay.stdout


def test_check_actual_dissent_and_raw_scores(sample):
    module, rows, out = sample
    with pytest.raises(ValueError, match="dissent position"):
        module.audit([{**rows[0], "position": 1}, *rows[1:]], out)
    # Change one score without changing the ranked answer.
    rows[1]["logp_no"] -= 0.25
    with pytest.raises(ValueError, match="error_nats"):
        module.audit(rows, out)


@pytest.mark.parametrize(
    ("truth", "field"),
    [
        ("NO", "block_lower_pp"),
        ("YES", "table_upper_nats"),
    ],
)
def test_reject_changed_contrast(sample, truth, field):
    module, _, out = sample
    path = out / "effects.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    row = next(
        r
        for r in rows
        if (r["truth"], r["metric"], r["group"], r["position"], r["block"])
        == (truth, "error", "all", "last_minus_early", "mean")
    )
    row[field] = str(float(row[field]) + 1)
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=field):
        module.audit(None, out)
