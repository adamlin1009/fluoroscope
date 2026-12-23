"""Check the public CLI and detect changes to synthetic or public CSV records."""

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
        "9,700",
        "Checked shared table labels",
    ):
        assert value in result.stdout


@pytest.mark.parametrize(
    "source,change,message",
    [
        ("crossover/results/counts.csv", {"ties": "1"}, "wording count"),
        ("crossover/results/counts.csv", {"margin_nats": "-2.6"}, "wording count"),
        ("wording/results/tables.csv", {"mention_nats": "1.0"}, "wording change"),
        ("wording/results/tables.csv", {"win_vote": "0"}, "wording change"),
        ("ensemble/results/tables.csv", {"original_ties": "1"}, "Original ensemble"),
        ("ensemble/results/tables.csv", {"subset": "remaining"}, "selection"),
        ("crossover/run-positions.csv", {"dissenter": "0"}, "selection"),
        ("order/results/tables.csv", {"size": "5"}, "dissent magnitude"),
        ("ensemble/results/precision.csv", {"minimum_pp": "8"}, "precision bounds"),
        ("ensemble/results/precision.csv", {"observed_pp": "12"}, "precision bounds"),
        ("order/results/tables.csv", {"ties": "1"}, "Order totals"),
        ("order/results/tables.csv", {"errors": "7"}, "Order totals"),
        # Keep the original naming gap unchanged while shifting the YES count.
        (
            "crossover/results/tables.csv",
            {"favor_vote": "0", "oppose_vote": "-1"},
            "original_errors",
        ),
        ("ensemble/results/paired/tables.csv", {"favor_vote": "1"}, "averaged_errors"),
        ("ensemble/results/paired/tables.csv", {"favor_nats": "0"}, "error_nats"),
        ("transfer/results/tables.csv", {"case": "other"}, "Transfer and reversal"),
        ("reversal/results/tables.csv", {"first": "B"}, "Inconsistent labels"),
    ],
)
def test_changed_shared_records(checks, monkeypatch, source, change, message):
    root = ROOT / "docs/research"
    read = checks.records

    def altered(path):
        rows = read(path)
        if path == root / source:
            yield next(rows) | change
        yield from rows

    monkeypatch.setattr(checks, "records", altered)
    with pytest.raises(ValueError, match=message):
        checks.reuse(root)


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


@pytest.mark.parametrize("n", [800, 412, 388])
def test_repeat_summaries(checks, tmp_path, n):
    wording = n == 800
    fits = checks.ADAPTERS if wording else checks.FITS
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
