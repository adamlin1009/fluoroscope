"""Only synthetic predictions enter the public replay tests."""

import csv
import subprocess
import sys

import pytest
import test_crossover_analysis as synthetic

analysis, panel = synthetic.analysis, synthetic.panel
DIFF = "wish_minus_mention"


@pytest.fixture
def public(analysis, panel):
    import replay_crossover

    inputs, fits, out = panel
    analysis.analyze(inputs, fits, out)
    return replay_crossover, out / "tables.csv", out / "effects.csv"


def test_public_replay(public):
    module, tables, effects = public
    lines = tables.read_text().splitlines()
    tables.write_text("\n".join([lines[0], *reversed(lines[1:])]))
    result = subprocess.run(
        [sys.executable, "-I", "-S", module.__file__, tables, effects],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Verified 42" in result.stdout
    # Seven nats per affected case, 49 of 100 observed, 41 and 57 at the limits.
    primary = next(line for line in result.stdout.splitlines() if line.startswith(DIFF))
    assert all(number in primary for number in ("3.430", "2.870", "3.990"))


@pytest.mark.parametrize(
    "block,field",
    [("4", "effect_pp"), ("mean", "block_lower_nats"), ("mean", "table_upper_pp")],
)
def test_changed_report(public, block, field):
    module, tables, effects = public
    with effects.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if (row["train_cue"], row["cue"], row["block"]) == ("wish", DIFF, block):
            row[field] = str(float(row[field]) + 1)
    with effects.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=field):
        module.replay(tables, effects)


def test_missing_case(public):
    module, tables, effects = public
    tables.write_text("\n".join(tables.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="six paired blocks"):
        module.replay(tables, effects)
