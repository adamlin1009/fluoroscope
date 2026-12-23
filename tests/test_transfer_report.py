"""Cross-check public levels, direct answers and their signed changes."""

import csv
from itertools import product
from pathlib import Path

import pytest
from test_transfer_analysis import synthetic_rows


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import transfer_report

    return transfer_report


def direct(module):
    return [
        {
            "fit": fit,
            "template": t,
            "letter": l,
            "query": q,
            "truth": "YES" if l == q else "NO",
            "logp_yes": -1,
            "logp_no": -1,
            "verdict": "NO",
        }
        for fit, t, l, q in product(module.FITS, module.LINES, "AB", "AB")
    ]


def test_checks_include_incorrect_replies_and_validate_truth(report):
    data = direct(report)
    assert sum(r["correct"] for r in report.direct_answers(data)) == 400
    with pytest.raises(ValueError, match="Incomplete"):
        list(report.direct_answers(data[1:]))
    data[0]["truth"] = "NO"
    with pytest.raises(ValueError, match="Incorrect"):
        list(report.direct_answers(data))


def test_cells_agree_with_public_pairs(report, tmp_path):
    from transfer_analysis import analyze

    rows = synthetic_rows()
    out = tmp_path / "data"
    analyze(rows, out)
    cells = list(report.counts(rows))

    def write(name, values):
        with (out / name).open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)

    write("counts.csv", cells)
    write("comprehension.csv", list(report.direct_answers(direct(report))))
    report.check_levels(out)
    cells[0]["sum_nats"] += 0.01
    write("counts.csv", cells)
    with pytest.raises(ValueError, match="disagree"):
        report.check_levels(out)
