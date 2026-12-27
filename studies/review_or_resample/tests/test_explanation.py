"""Known panels and generated paired fixtures. No study observations."""

import json
from itertools import combinations, permutations

import pytest

from studies.review_or_resample import analysis, explanation, gold_sensitivity
from studies.review_or_resample.tests.test_analysis import constant, rows


def _cell(data, reps=37):
    return explanation.analyze(data, reps=reps)["by_task"]["boolq"]["qwen"]


def test_joint_primary_and_transition_intervals_and_aggregate_only():
    fixture = rows((*analysis.PUBLIC, "stints"), n=5)
    for row in fixture:
        if None not in row["drafts"][:3]:
            row["pred"] = {"risk": 0.5, "value": 0.5}  # identical selection
    original = analysis.run(fixture, reps=53, seed=812)
    got = explanation.analyze(fixture, reps=53, seed=812)
    assert got == explanation.analyze(reversed(fixture), reps=53, seed=812)
    assert set(got["by_task"]) == set(analysis.PUBLIC)
    assert "private-group" not in json.dumps(got, allow_nan=False)
    gold = gold_sensitivity.analyze(fixture)
    transfer = {"primary_pp": [0, 0, 0]}
    check = explanation.verify(got, original, gold=gold, transfer=transfer)
    assert check["comparisons"] > 600 and check["max_abs_difference_pp"] < 1e-9
    with pytest.raises(ArithmeticError):
        explanation.verify(got, original, gold=gold, transfer={"primary_pp": [1, 0, 2]})
    got["five_task"]["olmo"]["review_minus_writer3"]["spoiled"][1] += 1
    with pytest.raises(ArithmeticError):
        explanation.verify(got, original)


def test_exact_copy_can_increase_matches_to_wrong_drafts_without_rescuing():
    data = constant([1, 1, 1, 1, 0, 0])
    for row in data:
        row["blind"] = [1, 1, 1]
    x = _cell(data)
    assert x["split_rate"] == [80] * 3
    assert x["review_minus_writer3"]["net"] == [0] * 3
    assert x["sample6_minus_writer3"]["rescued"] == [20] * 3
    assert x["review_minus_sample6"]["both_issued"] == [-20] * 3
    for reader in (*analysis.READERS, "pooled"):
        assert x["agreement"]["draft_wrong"][reader]["difference"] == [100] * 3
        assert x["agreement"]["draft_correct"][reader]["difference"] == [0] * 3


def test_blind_panel_failure_and_fair_tie():
    data = constant([1, 1, 1, 0, 0, 0], reader=1)
    for r in data:
        r["blind"] = [1, 1, None]
    x = _cell(data)
    assert x["review_minus_fresh_panel"]["left_only"] == [90] * 3
    assert x["fresh_panel_minus_sample6"]["right_only"] == [-45] * 3
    assert x["review_minus_sample6"]["both_issued"] == [45] * 3
    assert x["sample6_minus_writer3"]["rescued"] == [22.5] * 3
    assert x["sample6_minus_writer3"]["spoiled"] == [22.5] * 3
    missing = x["agreement"]["draft_wrong"]["mistral"]
    assert missing["paired_coverage"] == [0] * 3
    assert missing["difference"] == [None] * 3
    assert x["agreement"]["draft_correct"]["llama"]["paired_coverage"] == [100] * 3


def test_missing_reader_retains_its_assignment_mass():
    data = constant([1, 1, 1, 0, 0, 0], reader=1)
    for r in data:
        r["reads"][0][0] = None
    x = _cell(data)
    # Split mass 0.9. Llama receives the failed slot on 1/6 of these routes.
    assert x["review_minus_fresh_panel"]["right_only"] == [-15] * 3
    assert x["review_minus_sample6"]["both_issued"] == [37.5] * 3
    assert x["review_minus_sample6"]["right_only"] == [-7.5] * 3
    assert x["review_minus_sample6"]["net"] == [30] * 3
    assert x["agreement"]["draft_correct"]["llama"]["paired_coverage"][0] == pytest.approx(200 / 3)
    assert x["agreement"]["draft_wrong"]["llama"]["paired_coverage"][0] == 100


def test_missing_writer_preserves_only_one_start_and_sample_loses_it():
    for first in ([1, 1, 0], [0, 0, 1]):
        x = _cell(constant([*first, None, None, None], reader=1))
        assert x["split_rate"] == [5] * 3
        assert x["review_minus_sample6"]["left_only"] == [5] * 3
        assert x["sample6_minus_writer3"]["correct_deferred"] == [5 * first[0]] * 3
        assert x["sample6_minus_writer3"]["wrong_deferred"] == [5 * (1 - first[0])] * 3
        assert x["sample6_minus_writer3"]["net"] == [-5 * first[0]] * 3


def test_pairing_cancels_opposite_per_source_changes_in_every_draw():
    fixture = constant([1, 1, 1, 0, 0, 0], n=8)
    for i, r in enumerate(fixture):
        r["reads"] = [[(i // 2 + i) % 2] * 6 for _ in range(3)]
    out = explanation.analyze(fixture, reps=200)
    assert "five_task" not in out
    task = out["by_task"]["boolq"]
    assert task["equal_writers"]["review_minus_sample6"]["net"] == [0, 0, 0]
    assert task["qwen"]["review_minus_sample6"]["net"][1] < 0


def test_replication_matches_individual_assignments_and_ignores_recovery():
    fixture = rows(n=18, extended=True)
    x = _cell(fixture)
    for j, reader in enumerate(analysis.READERS):
        for bit, status in enumerate(("draft_wrong", "draft_correct")):
            opportunities = pairs = assisted = blind = 0
            for r in fixture:
                if r["writer"] != "qwen":
                    continue
                for start in combinations(range(6), 3):
                    if {r["drafts"][i] for i in start} != {0, 1}:
                        continue
                    for assignment in permutations(start):
                        k = assignment[j]
                        draft = r["drafts"][k]
                        if (draft == r["label"]) != bit:
                            continue
                        opportunities += 1
                        a, b = r["reads"][j][k], r["blind"][j]
                        if a is not None and b is not None:
                            pairs += 1
                            assisted += a == draft
                            blind += b == draft
            result = x["agreement"][status][reader]
            assert result["paired_coverage"][0] == pytest.approx(100 * pairs / opportunities)
            assert result["difference"][0] == pytest.approx(100 * (assisted - blind) / pairs)


def test_sparse_ratio_withholds_only_undefined_intervals():
    fixture = constant([1] * 6)
    for r in fixture[:2]:
        r["drafts"][0] = 0
    x = _cell(fixture, reps=101)
    assert x["agreement"]["draft_wrong"]["llama"]["assisted"] == [0, None, None]
    assert 0 < x["undefined_replicates"]["agreement/draft_wrong/llama/assisted"] < 101
    assert None not in x["review_minus_sample6"]["net"]
    with pytest.raises(ValueError, match="rosters"):
        explanation.analyze(fixture[:-1])
    with pytest.raises(ValueError):
        explanation.analyze([], reps=0)
