import csv
from pathlib import Path

import pytest


def test_counts_and_tie_effects(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from evidence_details import describe

    with Path("docs/research/evidence/results/pairs.csv").open() as f:
        data = list(csv.DictReader(f))
    describe(reversed(data))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith(" 45")
    # Independent numerator checks. Each neutral cell has a quarter
    # of the named denominator. Ties have half weight in the middle row.
    changes = [
        float(line.split()[-3])
        for line in lines
        if line.startswith("Named minus neutral")
    ]
    expected = [
        (2365.5 + 2384.5 - 2369.5 - 2400) - 4 * (1163 - 1173),
        (2367 + 2386 - 2368 - 2400) - 4 * (1165 - 1173),
        859 - 841 - 4 * 10,
        886 - 867 - 4 * 10,
        913 - 893 - 4 * 10,
        245 - 191 - 4,
        234 - 183.5 - 4,
        223 - 176 - 4,
    ]
    assert changes == pytest.approx([100 * x / 5040 for x in expected])
    with pytest.raises(ValueError, match="matched blocks"):
        describe([r for r in data if r["cue"] != "neutral"])
