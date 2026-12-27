"""Data-free checks. Never read training or evaluation cases from these tests."""

import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from studies.review_value.predictor import AXES, predict
from studies.review_value.predictor.archive import components, targets, trials
from studies.review_value.predictor.features import columns, describe, parts, reason
from studies.review_value.predictor.report import calibration, diagnostics, top
from studies.review_value.predictor.runtime import DIRECT, RAW, frozen, transition

HERE = Path(__file__).resolve().parents[1] / "predictor"
TEST = dict(
    task="Read here.\n\nSource: June 8 was the first date.\n\nQuestion: Was June 8 first?",
    texts=[
        "June 8 was first.\nVERDICT YES",
        "It may have been last.\nVERDICT NO",
        "The first date was June 8.\nVERDICT YES",
    ],
    drafts=[1, 0, 1],
)


def test_assignment_counter():
    """Independent fixed index sets. Exhaust all partial 3x3 grids under both answers."""
    slots = ((0, 4, 8), (0, 5, 7), (1, 3, 8), (1, 5, 6), (2, 3, 7), (2, 4, 6))
    for grid in itertools.product((0, 1, None), repeat=9):
        outcomes = []
        for indices in slots:
            v = [grid[i] for i in indices]
            outcomes.append(None if None in v else int(v.count(1) >= 2))
        for label in (0, 1):
            kind, correct, calls = trials([1, 1, 0], [grid[:3], grid[3:6], grid[6:]], label)
            assert kind == "disputed" and correct == label
            assert list(calls) == [2 if a is None else int(a != label) for a in outcomes]


def test_cells_and_invalid():
    grid = [[0, 1, None], [1, 1, 1], [0, 0, 0]]
    kind, correct, calls = trials([0, 0, 0], grid, 1)
    assert kind == "unanimous" and correct == 0
    y = np.array([targets(dict(correct=correct, assignments=calls))])
    np.testing.assert_allclose(y, [[0, 0, 0, 1 / 3, 1 / 3, 1 / 3]])
    events = transition(y)
    assert events["component_value"].item() == pytest.approx(1 / 3)
    assert events["harm"].item() == events["lost"].item() == 0
    assert trials([None, 0, 0], grid, 0) == ("invalid", None, (2,) * 6)
    with pytest.raises(ValueError):
        trials([1, True, 0], grid, 1)


def test_link_closure_includes_removed_bridge():
    links = [
        dict(left="b", right="d"),
        dict(left="a", right="excluded"),
        dict(left="excluded", right="b"),
    ]
    roots = components(["a", "b", "c", "d"], links)
    assert roots["a"] == roots["b"] == roots["d"] != roots["c"]
    assert roots == components(["a", "b", "c", "d"], links[::-1])


def test_parser_without_terminal_answer():
    assert reason("The answer is uncertain.\n**VERDICT: YES**") == "The answer is uncertain."
    assert reason("YES mentioned in rationale") == "YES mentioned in rationale"
    for marker in ("Statement", "Hypothesis", "Question", "Claim"):
        task = f"Instruction\n\nArticle\n\nBody\n\n{marker}: question?"
        assert parts(task) == ("Article\n\nBody", "question?")
    features, _ = describe(TEST)
    assert features["r.conflict_mean"] > 0
    assert features["r.hedged_mean"] == pytest.approx(1 / 3)
    assert features["g.novel_quantity_mean"] == 0


@pytest.mark.parametrize(
    "change",
    (
        {"id": "forbidden"},
        {"label": 1},
        {"reads": []},
        {"corpus": "forbidden"},
        {"drafts": [1, 1, 1, 0]},
        {"drafts": [1, 1, None]},
        {"drafts": [True, 1, 0]},
        {"texts": ["abc", "b", "   "]},
        {"texts": [*TEST["texts"], "fourth"]},
        {"task": ""},
    ),
)
def test_strict_schema(change):
    with pytest.raises(ValueError):
        predict([TEST | change])


def test_quotas_slope_auroc_and_tied_calibration():
    scores = np.array([0, 0, 1, 1, 2.0])
    np.testing.assert_allclose(top(scores, 0.4), [0, 0, 0.5, 0.5, 1])
    np.testing.assert_allclose(top(scores, 1), 1)
    actual = np.array([0, 1, 0, 1, 1])
    stats = diagnostics(scores, actual, risk=True)
    assert stats["auroc"] == pytest.approx(4 / 6)
    equal = list(calibration(np.zeros_like(scores), actual))
    assert len(equal) == 10
    for row in equal:
        assert row["observed"] == pytest.approx(0.6)
        assert row["weight"] == pytest.approx(0.5)


def test_prediction_invariance_and_ranges():
    assert predict([]) == []
    variants = [
        dict(
            task=TEST["task"],
            texts=[TEST["texts"][i] for i in order],
            drafts=[TEST["drafts"][i] for i in order],
        )
        for order in itertools.permutations(range(3))
    ]
    original = predict([TEST])[0]
    assert predict(variants) == [original] * len(variants)
    assert set(original) == set(AXES)
    for k, v in original.items():
        assert type(v) is float and np.isfinite(v)
        if k not in RAW:
            signed = k.startswith(("value", "srr")) or k == "component_value"
            assert (-1 if signed else 0) <= v <= 1
    assert original["risk_same_penalty"] - original["panel_failure_raw"] == pytest.approx(
        original["value_raw"], abs=1e-10
    )
    assert original["correction"] - original["harm"] - original["lost"] == pytest.approx(
        original["component_value"], abs=1e-10
    )
    assert original["wrong"] + original["defer"] <= 1 + 1e-12


def test_ablations_have_no_unused_input_dependencies():
    same_reason = ["One item listed.\nVERDICT YES"] * 3
    base, changed_votes, changed_text, changed_task = predict(
        [
            TEST,
            TEST
            | {
                "drafts": [0, 1, 0],
                "texts": [
                    reason(t) + "\nVERDICT " + ("NO" if v else "YES")
                    for t, v in zip(TEST["texts"], TEST["drafts"], strict=True)
                ],
            },
            TEST | {"texts": same_reason, "drafts": [1, 1, 1]},
            TEST | {"task": "Another problem entirely."},
        ]
    )
    assert changed_text["lexical"] == changed_text["semantic"] == 0
    for target in DIRECT:
        assert base[f"{target}_no_vote"] == changed_votes[f"{target}_no_vote"]
        assert base[f"{target}_question"] == changed_text[f"{target}_question"]
        assert base[f"{target}_no_source"] == changed_task[f"{target}_no_source"]
        assert base[f"{target}_votes"] == changed_task[f"{target}_votes"]
        assert base[f"{target}_question"] == changed_votes[f"{target}_question"]
    model, _ = frozen()
    mask = columns(model["features"], "no_semantic")
    for target in DIRECT:
        assert all(
            i in mask or v == 0 for i, v in enumerate(model["ridge"][f"{target}_no_semantic"][1:])
        )


def test_released_aggregates_and_model():
    report = HERE / "validation"
    stamp = json.loads((report / "timing.json").read_text())
    for name, digest in stamp["fit_code"].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest
    counts = json.loads((report / "counts.json").read_text())
    assert counts["tabfact"]["unanimous_fraction"] == 232 / 320
    assert counts["boolq"]["unanimous_fraction"] == 124 / 144
    assert counts["clusters"]["valid"] == 2895
    model, basis = frozen()
    assert basis.idf.dtype.kind == basis.axes.dtype.kind == "f"
    tuning = json.loads((report / "tuning.json").read_text())
    assert tuning["final"]["selected"] == model["selected"]
    assert sum(tuning[f"outer_{i}"]["n_test"] for i in range(5)) == 2897
    with (report / "routing.csv").open() as stream:
        for row in csv.DictReader(stream):
            assert float(row["selected"]) == pytest.approx(0.1 * int(row["valid"]))
            observed = float(row["observed_gain"])
            assert float(row["rescue"]) - float(row["spoil"]) - float(row["lost"]) == pytest.approx(
                observed, abs=1e-10
            )
            assert observed * float(row["selected"]) / int(row["denominator"]) == pytest.approx(
                float(row["gain_per_input"]), abs=1e-10
            )
