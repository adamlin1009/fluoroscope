"""Check the public CLI and corrupt small synthetic exports."""

import csv
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_compact_extras

    return check_compact_extras


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_public_cli():
    result = subprocess.run(
        [sys.executable, "-I", "-S", "scripts/check_compact_extras.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    for value in (
        "400 direct answers and found 40 errors",
        "25/25",
        "2661/5184",
        "116/216",
        "795/4704",
        "103/196",
        "19,200",
        "10,300",
    ):
        assert value in result.stdout


def test_comprehension(checks, tmp_path):
    path = tmp_path / "comprehension.csv"
    rows = []
    for fit, template, letter, query in product(
        checks.FITS, checks.TEMPLATES, "AB", "AB"
    ):
        yes = (letter == query) == (template in ("win", "new_win"))
        rows.append(
            {
                "fit": fit,
                "template": template,
                "letter": letter,
                "query": query,
                "truth": "YES" if yes else "NO",
                "verdict": "NO",
                "correct": int(not yes),
                "top_token": 8996,
                "logp_yes": -1,
                "logp_no": -1,
            }
        )
    assert checks.comprehension(write(path, rows)).total() == 200
    for change in (
        {"truth": "NO"},
        {"verdict": "YES"},
        {"correct": 1},
        {"logp_yes": -0.5},
        {"logp_no": "nan"},
        {"top_token": 14004},
    ):
        with pytest.raises(ValueError, match="answer"):
            checks.comprehension(write(path, [rows[0] | change, *rows[1:]]))
    with pytest.raises(ValueError, match="Incomplete"):
        checks.comprehension(write(path, rows[1:]))


def test_stability(checks, tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "SIZES", {"YES": 1})
    rows = [{"case": "one", "truth": "YES", "fit": fit} for fit in checks.FITS]
    tables = [
        dict(row, position=i, errors=errors, decisions=8)
        for row in rows
        for i, errors in enumerate((2, 2, 4), 1)
    ]
    bins = {f"errors_{i}": n for i, n in enumerate((1, 0, 2, 0, 1, 0, 0))}
    hist = [row | bins for row in rows]
    write(tmp_path / "tables.csv", tables)
    path = write(tmp_path / "stability.csv", hist)
    assert checks.stability(tmp_path) == {("YES", "base"): 3, ("YES", "adapters"): 72}
    for change in (
        {"truth": "NO"},
        {"errors_0": 0},
        {"errors_2": 1, "errors_3": 1},
        {"errors_0": 2, "errors_1": -2, "errors_2": 3},
    ):
        write(path, [hist[0] | change, *hist[1:]])
        with pytest.raises(ValueError, match="histogram"):
            checks.stability(tmp_path)
    write(path, hist[1:])
    with pytest.raises(ValueError, match="Incomplete"):
        checks.stability(tmp_path)
    # Keep the total error count but put seven errors in one position.
    # One cue was always correct, so at most six are possible there.
    write(path, hist)
    for row, errors in zip(tables, (0, 1, 7)):
        row["errors"] = errors
    write(tmp_path / "tables.csv", tables)
    with pytest.raises(ValueError, match="histogram"):
        checks.stability(tmp_path)


@pytest.mark.parametrize("wording", [True, False])
def test_repeat_summaries(checks, tmp_path, wording):
    fits, n = (checks.ADAPTERS, 800) if wording else (checks.FITS, 412)
    fields = {
        "decisions": n,
        "changed_margins": 0,
        "changed_verdicts": 0,
        "max_absolute_nats": 0,
    }
    if wording:
        fields["mean_absolute_nats"] = 0
    rows = [dict(fit=fit, **fields) for fit in fits]

    def replay(records):
        path = write(tmp_path / "repeats.csv", records)
        return checks.repeats(path, fits, n, check_mean=wording)

    assert replay(rows) == len(fits) * n
    for field in fields:
        with pytest.raises(ValueError, match="Unexpected"):
            replay([rows[0] | {field: 1}, *rows[1:]])
    with pytest.raises(ValueError, match="Duplicate"):
        replay(rows + rows[:1])
    with pytest.raises(ValueError, match="Incomplete"):
        replay(rows[1:])
