"""RewardBench alignment, answer ordering and random-triple comparison."""

from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def api():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import reward_math as math
        import reward_source as src
        import select_reward as acquire

        yield math, src, acquire


def fake_rows():
    # One numeric id shared across disjoint subsets, as in the source.
    fields = {
        ("a", 42): {"reference": 1, "fields": ("prompt 1", "good one", "bad one")},
        ("b", 42): {"reference": 0, "fields": ("prompt 2", "good two", "bad two")},
        ("a", 15): {"reference": 1, "fields": ("prompt 3", "good three", "bad three")},
    }
    data = {
        "model_type": "Seq. Classifier",
        "subset": ["b", "a", "a"],
        "id": [42, 15, 42],
        "text_chosen": [
            "prompt 2 good two",
            "prompt 3 good three",
            "prompt 1 good one",
        ],
        "text_rejected": ["prompt 2 bad two", "prompt 3 bad three", "prompt 1 bad one"],
        "scores_chosen": [[5], -1, 2],
        "scores_rejected": [[4], 3, 2],
        "results": [1, 0, 0],
    }
    return fields, data


def test_match_and_invert(api):
    _, src, _ = api
    items, data = fake_rows()
    assert src.parse(data, items) == {("a", 42): "T", ("b", 42): "0", ("a", 15): "0"}
    del data["id"]
    assert src.parse(data, items)[("b", 42)] == "0"
    data["text_chosen"][0] = "other response"
    with pytest.raises(ValueError, match="no unique"):
        src.parse(data, items)


@pytest.mark.parametrize(
    "k,v,status",
    [
        ("subset", ["b", "a", "b"], "duplicate"),
        ("id", [41, 15, 42], "unknown key"),
        ("results", [1, 1, 0], "direction"),
        ("model_type", "DPO", "other type"),
        ("text_chosen", ["prompt 2", None, "a"], "non-string"),
        ("scores_rejected", [4, 3], "incomplete"),
    ],
)
def test_exclude(api, k, v, status):
    _, src, _ = api
    items, d = fake_rows()
    d[k] = v
    with pytest.raises(ValueError, match=status):
        src.parse(d, items)


def test_unusable_matches_and_scores(api):
    _, src, _ = api
    items, d = fake_rows()
    d["text_rejected"][0] = "prompt 2 bad three"
    d["scores_chosen"][1] = [float("inf")]
    assert src.parse(d, items) == {("b", 42): "?", ("a", 15): "?", ("a", 42): "T"}


def brute(v):
    # Enumerate all realisations of the fair coins explicitly.
    out = []
    for row in v:
        trials = []
        for triple in combinations(range(len(row)), 3):
            values = row[list(triple)]
            cases = []
            for outcome in product(
                *[(0, 1) if z == 0.5 else (int(z),) for z in values]
            ):
                maj = int(sum(outcome) >= 2)
                selected = outcome[0]
                rand = sum(outcome) / 3
                cases.append(
                    [maj, selected, abs(maj - selected), rand, abs(maj - rand)]
                )
            trials.append(np.mean(cases, axis=0))
        out.append(np.mean(trials, axis=0))
    return np.array(out)


@pytest.mark.parametrize("m", [3, 4, 5, 7, 11])
def test_every_triple(api, m):
    calc, _, _ = api
    v = np.random.default_rng(95040).choice([0, 0.5, 1], size=(16, m))
    v[0] = 0.5
    v[1] = 1
    results = calc.committee(v)
    a, b = results["random"], results["selected"]
    expected = brute(v)
    actual = np.column_stack(
        [a.majority, b.pick, b.audit.override, a.pick, a.audit.override]
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(a.majority, b.majority, atol=1e-12)
    np.testing.assert_allclose(b.majority[0], 0.5)
    assert b.audit.override[0] == pytest.approx(0.25)
    assert b.audit.override[1] == 0
    for k, d in calc.committee(1 - v).items():
        assert np.allclose(results[k].pick, 1 - d.pick)
        assert np.allclose(results[k].audit.change, -d.audit.change)
        assert np.allclose(results[k].audit.override, d.audit.override)


def test_no_dependence_on_display_orientation(api):
    calc, _, _ = api
    v = np.array([[1, 0.5, 0.5], [0, 0, 1], [1, 1, 0]])
    y = np.array([1, 1, 0])
    idx, score = calc.order(v, y)
    assert score == pytest.approx([1 / 3, 0.5 / 3, 2.5 / 3])
    assert list(idx) == [2, 0, 1]
    vc, yc = v.copy(), y.copy()
    vc[1] = 1 - v[1]
    yc[1] = 1 - y[1]
    assert np.array_equal(calc.order(vc, yc)[0], idx)
    assert list(calc.order(np.ones_like(v), y)[0]) == [0, 1, 2]
    for bad in (v[:, :2], [[0, 1, 0.25]], [[1, 0, np.nan]]):
        with pytest.raises(ValueError):
            calc.committee(bad)


def test_replay_estimands(api):
    import replay_reward as replay

    rng = np.random.default_rng(5)
    v = rng.choice((0.5, 0, 1), size=(25, 12))
    y = rng.integers(2, size=25)
    replay.enumerate_votes(v)
    result = replay.statistics(v, y)
    for tag, answers in result.items():
        baseline = brute(v)[:, 1 if tag == "selected" else 3]
        a = (1 - abs(baseline - y)).mean()
        assert answers["baseline_pct"] == pytest.approx(100 * a)
        assert answers["corrected_pct"] - answers["lost_pct"] == pytest.approx(
            answers["gain_pp"]
        )


def test_cluster_ranking(api):
    import replay_reward as replay

    _, src, _ = api
    index = [{"subset": k, "prompt_sha256": str(i)} for i, k in enumerate(src.SAFETY)]
    index = index * 2
    v = np.array([[1, 0, 1, 0, 0, 0]] * len(index))
    y = np.ones(len(index))
    rank = np.tile([0, 0, 1, 1, 0, 0], (8, 1))
    ref = [{"prompt_sha256": str(i)} for i in range(8)]
    draws = replay.draws(index, v, y, ref, rank, np.ones(8), n=21)
    out = replay.statistics(v[:, [2, 3, 0, 1, 4, 5]], y)
    assert np.allclose(draws["pooled"][:, 0], out["random"]["gain_pp"])
    assert np.allclose(draws["pooled"][:, 1], out["selected"]["gain_pp"])
    assert np.allclose(draws["pooled"][:, 1:3], draws["pooled"][:, 3:])
    assert np.allclose(draws["respond_minus_refuse"], 0)
    # Duplicated prompts move together.
    w = replay.weights(np.random.default_rng(11), np.array([0, 1, 1, 2]), 100)
    assert np.all(w[:, 1] == w[:, 2]) and np.allclose(w.sum(axis=1), 1)
