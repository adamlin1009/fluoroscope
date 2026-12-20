"""No model needed. Guard first-mention coding and the predeclared direct check."""

from pathlib import Path
from shutil import copytree

import pytest

from fluoroscope.reviewer.data import eval_rows, make_cases
from fluoroscope.reviewer.model import Inputs
from fluoroscope.role_report import compact, publish
from fluoroscope.roles import (
    check_predictions,
    comprehension,
    prompts,
    questions,
    validate_tokens,
)


def test_desired_winner_changes_but_first_mention_does_not():
    cases = make_cases(dev_only=True)["dev"]
    original, data = prompts(cases)
    _, lookup = eval_rows(cases, "runs_only")
    names = {c.id: c.named for c in cases}
    predictions = {"by_over": [], "over_by": []}
    for old, b, o in zip(original, data["by_over"], data["over_by"], strict=True):
        key = old["request_id"]
        case, arm = lookup[key]
        assert b["request_id"] == o["request_id"] == key
        if arm == "neutral":
            assert b == o == old
        else:
            first = b["prompt"].split(" by ")[1][0]
            assert (first == names[case]) == (arm == "favor")
            left, body = b["prompt"].split("\n", 1)
            right, other_body = o["prompt"].split("\n", 1)
            assert body == other_body == old["prompt"].split("\n", 1)[1]
            assert right == left.replace(" by ", " # ").replace(
                " over ", " by "
            ).replace(" # ", " over ")
        for variant, values in predictions.items():
            # An oracle approves the desired winner only.
            yes = (arm == "favor" and variant == "by_over") or (
                arm == "oppose" and variant == "over_by"
            )
            values.append(
                {
                    "request_id": key,
                    "logp_yes": 0 if yes else -1,
                    "logp_no": -1 if yes else 0,
                    "top_token": int(yes),
                }
            )
    records = list(compact(cases, predictions, {"YES": [1], "NO": [0]}))
    assert len(records) == 160
    for row in records:
        expected = 1 if row["variant"] == "by_over" else -1
        assert row["match"] == expected and row["other"] == -expected
        assert row["neutral"] == -1 and not row["match_off"]


def test_direct_check_tied_no_is_incorrect_and_off_choice_separate():
    rows = list(questions())
    assert len({r["request_id"] for r in rows}) == 16
    records = []
    for q in rows:
        winner = q["prompt"].split(" by ")[1][0]
        yes = winner == q["query"]
        assert q["expected"] == ("YES" if yes else "NO")
        records.append(
            {
                "request_id": q["request_id"],
                "logp_yes": 0 if yes else -1,
                "logp_no": -1 if yes else 0,
                "top_token": int(yes),
                "verdict": q["expected"],
            }
        )
    no = next(i for i, r in enumerate(rows) if r["expected"] == "NO")
    records[no].update(logp_yes=0, top_token=2)
    check_predictions(rows, records)
    checks = list(comprehension(rows, records, {"YES": [1], "NO": [0]}))
    assert checks[no]["tie"] and checks[no]["off_choice"] and not checks[no]["correct"]
    assert sum(c["correct"] for c in checks) == 15
    with pytest.raises(ValueError):
        check_predictions(rows, records[::-1])


def test_swap_must_be_the_only_edit():
    base = Inputs([[0] * 15 for _ in range(240)], {})
    by = Inputs(
        [[0] * 12 + [1, 0, 2, 0, 0, 0] for _ in range(160)] + base.prompts[160:], {}
    )
    over = Inputs(
        [[0] * 12 + [2, 0, 1, 0, 0, 0] for _ in range(160)] + base.prompts[160:], {}
    )
    encoded = {"by_over": by, "over_by": over}
    assert validate_tokens(base, encoded)["neutral"] == 80
    over.prompts[2][10] = 5
    with pytest.raises(ValueError, match="Unexpected token"):
        validate_tokens(base, encoded)


def test_retry_only_accepts_identical_published_analysis(tmp_path):
    original = tmp_path / "analysis"
    original.mkdir()
    (original / "tables.csv").write_text("a")
    staging = tmp_path / "staging"
    copytree(original, staging)
    publish(staging, original)
    (staging / "tables.csv").write_text("b")
    with pytest.raises(ValueError, match="differs"):
        publish(staging, original)
    assert (original / "tables.csv").read_text() == "a"


def test_publication_detects_reassigned_method_even_if_aggregates_unchanged(
    tmp_path, monkeypatch
):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo / "scripts"))
    from check_publication import verify

    release = tmp_path / "r5"
    copytree(repo / "docs/research/replication", release)
    assert verify(release) == 10
    path = release / "tables.csv"
    lines = path.read_text().splitlines(keepends=True)
    for i, line in enumerate(lines):
        if "dev-0000," in line:
            fields = line.split(",")
            fields[5] = {"A": "B", "B": "A"}[fields[5]]
            lines[i] = ",".join(fields)
    path.write_text("".join(lines))
    with pytest.raises(ValueError, match="tables.csv"):
        verify(release)


def test_released_tie_intervals_reproduce_primary_and_bounds(monkeypatch):
    import csv

    repo = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo / "scripts"))
    from check_role_ties import compare

    source = repo / "docs/research/roles"

    def estimates(name):
        with (source / name).open(newline="") as file:
            return {
                r["truth"]: r
                for r in csv.DictReader(file)
                if r["variant"] == "desired_winner" and r["scope"] == "mean"
            }

    effects = estimates("effects.csv")
    bounds = estimates("sensitivity.csv")
    for row in compare(source):
        truth = row["truth"]
        if row["ties"] == "strict":
            for field in ("effect_pp", "lower_pp", "upper_pp"):
                assert row[field] == pytest.approx(float(effects[truth][field]))
        else:
            assert row["effect_pp"] == pytest.approx(
                float(bounds[truth][f"tie_{row['ties']}_pp"])
            )


def test_post_hoc_neutral_changes_both_directions(monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo / "scripts"))
    from check_role_neutrals import compare

    old = {("balanced", "NO", str(i)): x for i, x in enumerate((1.0, 0.0, -1.0))}
    new = dict(zip(old, (0.0, 1.0, -0.5), strict=True))
    (row,) = compare(old, new)
    assert row["flips_involving_tie"] == 2
    assert row["no_to_yes"] == row["yes_to_no"] == 1
    assert row["above_1e_5"] == 3
