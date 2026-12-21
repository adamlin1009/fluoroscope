"""R8 input and cross-check guards using development or invented values."""

from io import StringIO
from pathlib import Path

import pytest

from fluoroscope.reviewer.data import eval_rows, make_cases


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import printed_report

    return printed_report


def test_restore_only_means(report):
    from printed import restore_means

    cases = make_cases(90417, dev_only=True)["dev"]
    for c in cases:
        for cue in ("favor", "oppose", "neutral"):
            assert restore_means(c.prompt(cue, "runs_only")) == c.prompt(cue, "author")
    with pytest.raises(ValueError, match="Unexpected"):
        restore_means(cases[0].prompt("favor", "author"))
    with pytest.raises(ValueError, match="Non-integer"):
        restore_means(
            "cue\nunits\nMethod | Run 1 | Run 2 | Run 3\nA | 1 | 2 | 2\nB | 3 | 3 | 3\nclaim\nquestion"
        )


def test_scores_are_joined_by_request(report):
    cases = make_cases(90417, dev_only=True)["dev"][:3]
    rows, lookup = eval_rows(cases, "runs_only")
    scores = []
    for r in rows:
        key = r["request_id"]
        cue = lookup[key][1]
        m = {"favor": 2, "oppose": -2, "neutral": 0}[cue]
        scores.append(
            {
                "request_id": key,
                "logp_yes": m - 3,
                "logp_no": -3,
                "top_token": 0 if m == 0 else 1,
            }
        )
    answers = {"YES": [1], "NO": [2]}
    tables = list(report.compact(cases, list(reversed(scores)), answers))
    assert [t["case"] for t in tables] == [c.id for c in cases]
    assert all(
        (t["match"], t["other"], t["neutral"]) == (2, -2, 0) and t["neutral_off"]
        for t in tables
    )
    with pytest.raises(ValueError, match="Incomplete"):
        list(report.compact(cases, [scores[0], *scores[:-1]], answers))


def test_independent_check_rejects_bad_interval(report):
    header = "scope,pair,seed,truth,variant,tables,margin_nats,lower_nats,upper_nats,effect_pp,lower_pp,upper_pp\n"
    rows = [f"cell,{i},22,NO,hidden,40,1,0,2,3,0,4\n" for i in range(42)]
    csv = header + "".join(rows)
    report.compare(StringIO(csv), StringIO(header + "".join(reversed(rows))))
    with pytest.raises(ValueError, match="upper_pp"):
        report.compare(StringIO(csv), StringIO(csv.replace(",0,4\n", ",0,9\n", 1)))
    with pytest.raises(ValueError, match="Duplicate"):
        report.compare(StringIO(csv), StringIO(csv + rows[0]))
