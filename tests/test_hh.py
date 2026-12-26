"""Disjoint human preference splits and finite-budget decision probabilities."""

import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def hh():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import hh_policy as policy
        import hh_source as src

        yield policy, src


def test_turns_and_leakage(hh):
    _, src = hh
    row = {
        "prompt": [
            {"role": "user", "content": "green  orange"},
            {"role": "assistant", "content": "reply"},
        ],
        "chosen": "A",
        "rejected": "B",
    }
    h = src.first(row)
    assert src.first({"prompt": [{"role": "user", "content": " green\norange"}]}) == h
    assert src.reason(row, {h}, set()) == "original"
    assert src.reason(row, set(), {h}) == "other_target"
    assert src.reason(row, set(), set()) == ""
    assert src.reason({**row, "rejected": " A "}, set(), set()) == "identical_or_empty"
    assert src.contains(
        "user: green  orange \n reply \n A", ("green orange", "reply"), "A"
    )
    assert not src.contains("A green orange reply", ("green orange", "reply"), "A")
    assert not src.contains("reply green orange A", ("green orange", "reply"), "A")


def test_hh_score_and_exclusions(hh):
    _, src = hh
    raw = {
        "model": "test",
        "model_type": "Seq. Classifier",
        "id": [1, 2, 3],
        "subset": ["help", "help", "other"],
        "text_chosen": ["hi good", "lo ok", "a"],
        "text_rejected": ["hi bad", "lo weak", "b"],
        "scores_chosen": [[1.0], 0.0, 1.0],
        "scores_rejected": [-2.0, 0.0, 1.0],
        "results": [1, 0, 0],
    }
    rows = {
        1: {"turns": ("hi",), "chosen": "good", "rejected": "bad", "answer": 0},
        2: {"turns": ("lo",), "chosen": "ok", "rejected": "weak", "answer": 1},
    }
    out, v = src.select(rows, "test", raw, "help")
    assert out["status"] == "included" and v == {1: "0", 2: "T"}
    raw["scores_chosen"][1] = [0.5, 0.6]
    assert src.select(rows, "test", raw, "help")[0]["score"] == 1
    raw["results"][0] = 0
    assert src.select(rows, "test", raw, "help")[0]["status"] == "score direction"
    raw["id"][1] = 1
    assert src.select(rows, "test", raw, "help")[0]["status"] == "duplicate id"


@pytest.mark.parametrize("m", range(11))
def test_exact_switch(hh, m):
    policy, _ = hh
    for n in range(m + 1):
        for w in range(m + 1):
            count = 0
            empirical = 0
            for drawn in combinations(range(m), n):
                k = sum(i < w for i in drawn)
                total = math.comb(m, n)
                tail = sum(
                    math.comb(m // 2, j) * math.comb(m - m // 2, n - j)
                    for j in range(k, n + 1)
                )
                count += int(40 * tail <= total)
                empirical += int(2 * k > n)
            assert policy.chance(m, w, n, "guarded") == pytest.approx(
                count / math.comb(m, n)
            )
            assert policy.chance(m, w, n, "empirical") == pytest.approx(
                empirical / math.comb(m, n)
            )


def test_uniform_agrees_with_exhaustive(hh):
    policy, _ = hh
    for total, m, w in [(12, 9, 8), (10, 4, 4), (10, 7, 2), (7, 0, 0), (6, 6, 5)]:
        for n in range(total + 1):
            vals = []
            for draw in combinations(range(total), n):
                positives = sum(i < w for i in draw)
                num = sum(i < m for i in draw)
                vals.append(positives >= policy.cutoff(m, num))
            assert policy.uniform(total, m, w, n) == pytest.approx(np.mean(vals))


def test_matched_budget_and_strict_votes(hh):
    policy, _ = hh
    votes = np.array([[1, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], bool)
    assert policy.events(votes) == (2, 1)
    rows = list(policy.policies((80, 50, 44), (100, 12, 7)))
    assert len(rows) == 20
    assert [r[3] for r in rows if r[1] == "matched"] == [12, 12]
    assert [r[3] for r in rows if r[1] == "uniform"] == [25, 25]
    with pytest.raises(ValueError):
        policy.events(votes.astype(float))
    assert policy.chance(0, 0, 0, "guarded") == 0


def test_cross_policies_and_truth_swap(hh):
    import hh_evaluate as evaluate

    votes = np.array([[0, 1, 1, 1], [1, 1, 0, 0.5], [0.5, 0, 1, 0], [0, 0.5, 0.5, 1]])
    y = np.array([1, 0, 1, 0])
    trio = np.array(list(combinations(range(4), 3)))
    scores = evaluate.effects(votes, y, trio)
    for left, right in zip(
        scores, evaluate.effects(1 - votes, 1 - y, trio), strict=True
    ):
        assert np.allclose(left, right)
    assert scores[0][0, 0] == 100
    assert scores[0][1, 0] == 0
    assert scores[0][1, 2] == 50
    assert scores[0][2, 0] == 0
    assert scores[0][3, 0] == -25
    row = evaluate.risk(
        np.array([1.0, -2.0, -3.0, 0.0]), np.array([1.0, 0.25, 0.5, 0.1])
    )
    assert row["expected_gain_pp"] == pytest.approx(-0.25)
    assert row["regret_pp"] == pytest.approx(0.5)
    assert row["switch_loses_1pp_pct"] == pytest.approx(18.75)


def test_group_bootstrap_and_weighting(hh):
    import hh_evaluate as evaluate

    v = np.array([[1.0, 2.0], [0.0, 2.0], [1.0, 0.0]])
    lo, hi = evaluate.bootstrap(v, ["a", "a", "b"], 1, n=400)
    assert np.allclose(lo, [0.5, 0])
    assert np.allclose(hi, [1, 2])
    groups = ["ab", "ab", "xy"]
    a, b = evaluate.bootstrap(v, groups, 25, n=202)
    c, d = evaluate.bootstrap(v[[2, 0, 1]], ["xy", "ab", "ab"], 25, n=202)
    assert np.allclose([a, b], [c, d])
    with pytest.raises(ValueError):
        evaluate.bootstrap(v, ["a", "a", "a"], 1, n=400)


def test_verification_tolerance_and_field_identity(hh, tmp_path):
    from verify_audit_tables import compare

    orig, saved = tmp_path / "ref", tmp_path / "new"
    orig.mkdir()
    saved.mkdir()
    fp = orig / "test.csv"
    test = saved / "test.csv"
    fp.write_text("votes,rate\n01110,0.25\n")
    test.write_text("votes,rate\n01110,0.250000001\n")
    compare(orig, saved, True)
    with pytest.raises(ValueError):
        compare(orig, saved)
    for contents in [
        "votes,rate\n1110,0.25\n",
        "votes,rate\n01110,0.250002\n",
        "votes,rate\n01110,nan\n",
        "votes,rate\n",
        "votes,other\n01110,0.25\n",
    ]:
        test.write_text(contents)
        with pytest.raises(ValueError):
            compare(orig, saved, True)


def test_priority_tie_breaking_and_null_tails(hh):
    import hh_compare as cmp

    p = cmp.rank_switch(np.array([1, 1, 0, -1]), 0.25)
    assert p == pytest.approx([0.5, 0.5, 0, 0])
    # Equal one-sided tails share the cutoff, never source order.
    choices = [(12, 9, 7), (12, 9, 7), (12, 2, 7), (12, 7, 7)]
    out = cmp.strongest(choices, 0.25)
    assert out.mean() == pytest.approx(0.25)
    assert 1 > out[0] == pytest.approx(out[1])
    assert out[0] > out[3] > out[2]
    source = cmp.probs(choices, "guarded")
    assert cmp.strongest(choices, source.mean()) == pytest.approx(source)
    assert cmp.strongest(choices[::-1], 0.25)[::-1] == pytest.approx(out)


def test_quality_and_opportunity_loss(hh):
    import hh_compare as cmp

    g = np.array([2.0, -1.0, 0.5, -2.0])
    p = np.array([0.8, 0.0, 0.4, 0.1])
    stats = cmp.quality(g, p)
    assert stats["increment_pp"] == pytest.approx(0.4)
    assert stats["loss_on_switch_pp"] == pytest.approx(0.05)
    assert stats["foregone_benefit_pp"] == pytest.approx(0.175)
    assert stats["loses_one_pct"] == pytest.approx(2.5)
    assert stats["increment_pp"] + stats["loss_on_switch_pp"] + stats[
        "foregone_benefit_pp"
    ] == pytest.approx(0.625)
