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
    assert "Verified 294 paired effects and reconciled 192" in result.stdout
    # Seven nats per affected case, 49 of 100 observed, 41 and 57 at the limits.
    primary = next(line for line in result.stdout.splitlines() if line.startswith(DIFF))
    assert all(number in primary for number in ("3.430", "2.870", "3.990"))


@pytest.mark.parametrize(
    "cue,block,field",
    [
        (DIFF, "4", "effect_pp"),
        (DIFF, "mean", "block_lower_nats"),
        (DIFF, "mean", "table_upper_pp"),
        ("wish", "mean", "margin_nats"),
        ("mention", "3", "table_lower_nats"),
        ("favor", "mean", "ties"),
        ("oppose", "0", "off_choice"),
    ],
)
def test_changed_report(public, cue, block, field):
    module, tables, effects = public
    with effects.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if (row["train_cue"], row["cue"], row["block"]) == ("wish", cue, block):
            cast = int if field in ("ties", "off_choice") else float
            row[field] = str(cast(row[field]) + 1)
    with effects.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=field):
        module.replay(tables, effects)


@pytest.mark.parametrize("field", ["yes", "margin_nats", "decisions"])
def test_changed_counts(public, field):
    module, tables, effects = public
    counts = effects.with_name("counts.csv")
    with counts.open() as stream:
        rows = list(csv.DictReader(stream))
    rows[0][field] = (float if field == "margin_nats" else int)(rows[0][field]) + 1
    with counts.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="count"):
        module.replay(tables, effects)


def test_truncated_report_cannot_silently_pass_as_averaged(public):
    module, tables, effects = public
    with effects.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["cue"] == DIFF]
    with effects.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="294"):
        module.replay(tables, effects)


def test_missing_case(public):
    module, tables, effects = public
    tables.write_text("\n".join(tables.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="six paired blocks"):
        module.replay(tables, effects)
