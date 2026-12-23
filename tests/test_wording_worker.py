from pathlib import Path

import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import wording_report
    import wording_worker

    return wording_worker, wording_report


def predictions(n):
    return [
        {
            "request_id": str(i),
            "logp_yes": -0.7,
            "logp_no": -0.7,
            "verdict": "NO",
            "top_token": 8996,
        }
        for i in range(n)
    ]


def test_predictions_and_ties(modules):
    worker, _ = modules
    data = predictions(2416)
    prompts = [{"request_id": r["request_id"]} for r in data]
    worker.validate(data, prompts)
    for change in (
        {"verdict": "YES"},
        {"request_id": "missing"},
        {"logp_no": float("nan")},
        {"logp_yes": -0.5, "verdict": "YES"},
        {"top_token": -1},
        {"fit": "base"},
    ):
        with pytest.raises(ValueError):
            worker.validate([{**data[0], **change}, *data[1:]], prompts)
    with pytest.raises(ValueError):
        worker.validate(data[:-1], prompts)


def test_repeat(modules):
    _, report = modules
    a, b = predictions(800), predictions(800)
    b[1].update(logp_yes=-0.5, verdict="YES")
    diff = report.repeat("demo", a, b)
    assert diff["changed_margins"] == diff["changed_verdicts"] == 1
    assert diff["mean_absolute_nats"] == pytest.approx(0.2 / 800)
    with pytest.raises(ValueError):
        report.repeat("demo", a, b[::-1])


def test_comprehension_and_polarity(modules):
    _, report = modules
    import wording_inputs

    checks = [{**p, **r} for r in wording_inputs._checks() for p in predictions(1)]
    all_rows = [{**r, "fit": fit} for fit in report.FITS for r in checks]
    assert sum(x["correct"] for x in report.check_comprehension(all_rows)) == 200
    for invalid in (
        all_rows[:-1],
        all_rows + all_rows[:1],
        [{**all_rows[0], "truth": "wrong"}, *all_rows[1:]],
    ):
        with pytest.raises(ValueError):
            report.check_comprehension(invalid)
