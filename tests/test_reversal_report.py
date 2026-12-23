"""Direct checks and the compact aggregate cross-check must retain failures."""

import csv
from itertools import product
from pathlib import Path

import pytest
from test_reversal_analysis import synthetic_rows


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import reversal_report

    return reversal_report


def questions(module):
    return [
        {
            "fit": fit,
            "frame": frame,
            "lead": lead,
            "relation": relation,
            "query": query,
            "truth": "YES"
            if query == (lead if relation == "above" else ("B" if lead == "A" else "A"))
            else "NO",
            "logp_yes": -1,
            "logp_no": -1,
            "verdict": "NO",
        }
        for fit, frame, lead, relation, query in product(
            module.FITS, module.FRAMES, "AB", ("above", "below"), "AB"
        )
    ]


def test_comprehension(report):
    rows = questions(report)
    assert sum(r["correct"] for r in report.direct(rows)) == 200
    with pytest.raises(ValueError, match="Missing"):
        list(report.direct(rows[:-1]))
    rows[0]["truth"] = "NO"
    with pytest.raises(ValueError, match="label"):
        list(report.direct(rows))


def test_rank_cell_sums(report, tmp_path):
    from reversal_analysis import analyze

    data = synthetic_rows()
    path = tmp_path / "results"
    analyze(data, path)
    counts = list(report.counts(data))

    def write(name, rows):
        with (path / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write("counts.csv", counts)
    write("comprehension.csv", list(report.direct(questions(report))))
    report.check(path)
    counts[0]["sum_nats"] += 0.5
    write("counts.csv", counts)
    with pytest.raises(ValueError, match="disagree"):
        report.check(path)
