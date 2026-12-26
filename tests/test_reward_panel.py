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


def test_exact_error_control(api):
    import math

    import reward_fixed as fixed

    for m in range(1, 16):
        for n in range(1, m + 1):

            def exact(count, critical, pop=m, draws=n):
                return sum(
                    math.comb(count, k) * math.comb(pop - count, draws - k)
                    for k in range(critical, draws + 1)
                ) / math.comb(pop, draws)

            cut = fixed.critical(m, n)
            assert exact(m // 2, cut) <= 0.025 < exact(m // 2, cut - 1)
            win = np.arange(m + 1)
            _, p, q, t, e = fixed.outcomes(np.full_like(win, m), win, n)
            for w in win:
                assert p[w] == pytest.approx(exact(w, cut))
                assert q[w] == pytest.approx(exact(m - w, cut))
                assert e[w] == pytest.approx(exact(w, n // 2 + 1))
                assert t[w] == (2 * w == m and n == m)
                assert p[w] * (2 * w <= m) + q[w] * (2 * w >= m) <= 0.05 + 1e-12


def test_census_recovers_ties(api):
    import reward_fixed as fixed

    m = np.array([0, 3, 3, 2, 4])
    w = np.array([0, 2, 1, 1, 1])
    a, b = fixed.cost(m, w, 10, 4)
    assert a["correct_direction_pct"] == 60.0
    assert a["tie_established_pct"] == 40.0
    assert a["unresolved_pct"] == 0.0
    assert b[0]["regret_pp"] == 2.0
    assert b[1]["regret_pp"] == 6.0
    assert b[2]["regret_pp"] == 0.0
    assert b[3]["regret_pp"] == 0.0
    with pytest.raises(ValueError):
        fixed.outcomes(m, w, 0)
    with pytest.raises(ValueError):
        fixed.outcomes(w, m, 2)


def test_fixed_trios_and_oracle(api):
    import reward_fixed as fixed

    correct = np.array([[1, 0, 0], [1, 0.5, 0], [0, 1, 1], [0.5, 1, 1], [0, 0, 0]])
    rows, cases = fixed.triples(correct)
    assert cases == 3
    assert rows[0]["gain_pp"] == 0.0
    assert rows[0]["untied_wins"] == 1
    assert rows[0]["untied_disagreements"] == 2
    s = fixed.summary(np.array([-3.0, 0.5, 1.0, 0.0]))
    assert s["win_one"] == 1 and s["lose_one"] == 1
    assert s["oracle_increment_pp"] == pytest.approx(0.375)
