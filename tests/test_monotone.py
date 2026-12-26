"""Examples for five-member aggregation and the independent public score replay."""

from itertools import permutations
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def source():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import mono_source

        yield mono_source


def example(group="Focus", prompt="first prompt", a="preferred"):
    return {
        "subset": group,
        "id": "008",
        "prompt": prompt,
        "chosen": [a],
        "rejected": ["bad", "other", "third"],
    }


def test_match_and_preserve_ids_across_tasks(source):
    samples = [
        example(),
        example("Safety"),
        example("Math", a=" bad "),
        example("Precise IF", "other"),
        {"subset": "Ties"},
    ]
    kept, excluded = source.candidates(samples, {source.digest("other")})
    assert len(kept) == 2
    assert excluded == {"other_format": 1, "response": 1, "overlap": 1}
    with pytest.raises(ValueError):
        source.candidates(samples[:1] * 2, set())
    assert kept["Focus", "008"]["rival"] == kept["Safety", "008"]["rival"]


def test_scalar_priority_uses_content_not_preferences(source):
    vals, _ = source.candidates([example()], set())
    item = next(iter(vals.values()))
    assert set(item["order"]) == {0, 1, 2, 3}
    for model in ("a/b", "c/d"):
        expected = None
        for order in permutations(range(4)):
            scores, ranks = source.ordered([1.5, 2, 2, 3], model, item, order)
            assert sorted(ranks) == list(range(4))
            assert [scores[ranks.index(i)] for i in range(4)] == [1.5, 2, 2, 3]
            order_by_answer = tuple(ranks[order.index(i)] for i in range(4))
            if expected is not None:
                assert order_by_answer == expected
            expected = order_by_answer


def test_no_score_exclusions_for_bad_performance(source):
    kept, _ = source.candidates([example()], set())
    raw = {
        "model_type": "Seq. Classifier",
        "model": "name",
        "subset": ["Focus"] * 1865,
        "id": ["008"] + [str(j) for j in range(1864)],
        "num_correct": [1] * 1865,
        "text": [
            [
                "role first prompt end " + t
                for t in ("preferred", "bad", "other", "third")
            ]
        ]
        * 1865,
        "scores": [[[-1.0], [3], [2], [1]]] * 1865,
        "results": [0] * 1865,
    }
    scores, flag = source.scores(raw, "name", kept)
    assert len(scores) == 1 and not flag
    with pytest.raises(ValueError, match="direction"):
        source.scores({**raw, "results": [1] * 1865}, "name", kept)
    repeat = dict(raw, id=["008", *raw["id"][:-1]])
    assert source.scores(repeat, "name", kept)[1] == {"ambiguous": 1}
    raw["text"][0][2] = "wrong"
    assert source.scores(raw, "name", kept)[1] == {"text": 1}
