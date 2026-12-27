"""Fabricated private pairs and anonymous joint histograms only."""

import json
from collections import Counter
from copy import deepcopy
from itertools import product
from math import sqrt
from random import Random

import numpy as np
import pytest
from scipy.stats import binom

from studies.review_or_resample import public_check as public
from studies.review_or_resample import recount
from studies.review_or_resample.reference import six_draw

PRIMARY, FRESH = public.EFFECTS


def _row(i, writer, w, *, panel=1, blind=(1, 1, None), label=1, task="tabfact"):
    return {
        "id": f"private-id-{task}-{i}",
        "group": f"private-group-{task}-{i}",
        "corpus": task,
        "writer": writer,
        "label": label,
        "drafts": list(w),
        "reads": [[panel if v is not None else None for v in w] for _ in range(3)],
        "blind": list(blind),
        "solo": None,
        "source": "secret-only",
        "pred": {"value": "secret-only"},
    }


def _opposed():
    rows = []
    for i in (0, 1):
        for j, name in enumerate(public.WRITERS):
            majority = (i + j) % 2
            rows.append(_row(i, name, [majority] * 5 + [1 - majority], panel=1 - majority))
    return rows


def test_all_ternary_writer_patterns_both_labels_and_scalar_recount():
    rng = Random(877)
    pairs, expected = [], Counter()
    for i, (w, y) in enumerate(product(product((0, 1, None), repeat=6), (0, 1))):
        blind = rng.choices([None, 0, 1], k=3)
        values = []
        for name in public.WRITERS:
            r = _row(i, name, w, blind=blind, label=y)
            r["reads"] = [
                [None if v is None else rng.choice((0, 1, None)) for v in w] for _ in range(3)
            ]
            mass = recount.enumerate_row(r).mass
            for policy in ("sample6", "fresh_panel"):
                numerator = (mass["review"][0] - mass[policy][0]) * 120
                assert abs(numerator - round(numerator)) < 1e-12
                values.append(round(numerator))
            pairs.append(r)
        expected[tuple(values)] += 1
    hist = public.make(pairs)
    assert hist == {"tabfact": [[*v, n] for v, n in sorted(expected.items())]}
    assert sum(x[-1] for x in hist["tabfact"]) == 1458


def test_natural_verdict_only_ties_missing_assignment_and_unanimity():
    rows = []
    for m in public.WRITERS:
        # 108 split orders on a 3–3 bank. Blind defers despite two correct votes.
        tie = _row(0, m, [1, 1, 1, 0, 0, 0])
        tie["recovered"] = [[None] * 6] * 3
        rows.append(tie)
        # Of the 20 orders starting in slot 0, two are unanimous. The other
        # 18 orders must defer even though both remaining readers are right.
        partial = _row(1, m, [1, 1, 1, 0, 0, 0], blind=[1, 1, 1])
        partial["reads"][0][0] = None
        rows.append(partial)
        # Incomplete six-vote policy defers on its 54 valid split orders.
        rows.append(_row(2, m, [1, 1, 0, 0, 0, None]))
        rows.append(_row(3, m, [None] * 6))
        rows.append(_row(4, m, [0] * 6))
    assert public.make(rows)["tabfact"] == [
        [0, 0, 0, 0, 2],
        [36, -18, 36, -18, 1],
        [54, 54, 54, 54, 1],
        [54, 108, 54, 108, 1],
    ]


def test_no_identifiers_source_order_synthetic_or_verdict_orientation():
    rows = _opposed()
    original = public.make(rows)
    assert original == {"tabfact": [[-60, 0, 60, 60, 1], [60, 60, -60, 0, 1]]}
    assert original == public.make([*rows[::-1], {"corpus": "stints"}])
    changed = deepcopy(rows)
    for r in changed:
        r["group"] = "different-" + r["group"]
        r["id"] = "different-" + r["id"]
        r["label"] = 1 - r["label"]
        for v in [r["drafts"], r["blind"], *r["reads"]]:
            v[:] = [None if x is None else 1 - x for x in v]
    assert public.make(changed) == original
    hist = json.dumps(original)
    public_result = json.dumps(public.replay(original), allow_nan=False)
    for forbidden in ("secret-only", "private-id", "private-group", "stints", "pred", "label"):
        assert forbidden not in hist and forbidden not in public_result
    assert public.replay(original) == public.replay({"tabfact": original["tabfact"][::-1]})


def test_paired_cancellation_and_exact_bootstrap_variance():
    result = public.replay(public.make(_opposed()))
    assert "five_task" not in result
    r = result["by_task"]["tabfact"]
    assert r["groups"] == r["bins"] == r["singletons"] == 2
    assert r[PRIMARY]["equal_writers"] == [0, 0, 0]
    assert r[FRESH]["equal_writers"] == [25, 25, 25]
    assert r["exact_bootstrap_se_pp"][PRIMARY]["qwen"] == pytest.approx(50 / sqrt(2))
    assert r["exact_bootstrap_se_pp"][PRIMARY]["equal_writers"] == 0
    # Changing only the coupling leaves both marginal distributions unchanged.
    same = {"tabfact": [[-60, 0, -60, 0, 1], [60, 60, 60, 60, 1]]}
    other = public.replay(same)["by_task"]["tabfact"]
    assert other[PRIMARY]["equal_writers"] == [0, -50, 50]
    assert other[PRIMARY]["qwen"] == r[PRIMARY]["qwen"]
    assert other[PRIMARY]["olmo"] == r[PRIMARY]["olmo"]
    assert other["exact_bootstrap_se_pp"][PRIMARY]["equal_writers"] == pytest.approx(50 / sqrt(2))


def test_equal_task_weight_and_independent_point_reference():
    rows = []
    for j, task in enumerate(public.PUBLIC):
        for i in range(2 + j):
            for m in public.WRITERS:
                if j == 0:
                    rows.append(_row(i, m, [0] * 5 + [1], task=task))
                else:
                    rows.append(_row(i, m, [1] * 6, task=task))
    result = public.replay(public.make(rows))
    assert result["five_task"][PRIMARY]["equal_writers"] == [10, 10, 10]
    assert result["five_task"][FRESH]["equal_writers"] == [10, 10, 10]
    assert result["five_task"]["mc95_pp"][PRIMARY]["qwen"] == [[10, 10], [10, 10]]
    assert result["five_task"]["exact_bootstrap_se_pp"][PRIMARY]["olmo"] == 0
    rng = Random(922)
    for r in rows:
        r["drafts"] = rng.choices((1, 1, 0, 0, None), k=6)
        r["reads"] = [
            [None if v is None else rng.choice((0, 1, 1, None)) for v in r["drafts"]]
            for _ in range(3)
        ]
    hist = public.make(rows)
    actual = public.replay(hist)
    ref = six_draw.run(rows, reps=25)
    for key, policy in zip((PRIMARY, FRESH), ("sample6", "fresh_panel"), strict=True):
        for name in ("qwen", "olmo", "equal_writers"):
            goal = ref["five_task_review_minus_pp"][policy][name][0]
            assert actual["five_task"][key][name][0] == pytest.approx(goal)
            for task in public.PUBLIC:
                t = ref["by_task"][task]
                expected = (
                    t["both_writers_review_minus_pp"]
                    if name == "equal_writers"
                    else t["writers"][name]["review_minus_pp"]
                )
                assert actual["by_task"][task][key][name][0] == pytest.approx(expected[policy][0])


def test_monte_carlo_ranks_and_fixed_multinomial_stream():
    hist = {"scitail": [[-60, 0, 60, 60, 32], [60, 60, -60, 0, 53]]}
    result = public.replay(hist)["by_task"]["scitail"]
    freq = np.random.default_rng(730110).multinomial(85, [32 / 85, 53 / 85], size=10000)
    ordered = np.sort(50 * (freq[:, 1] - freq[:, 0]) / 85)
    expected = np.percentile(ordered, [2.5, 97.5])
    np.testing.assert_allclose(result[PRIMARY]["qwen"][1:], expected, rtol=0, atol=1e-12)
    for j, p in enumerate((0.025, 0.975)):
        low, high = binom.ppf([0.025, 0.975], 10000, p).astype(int)
        assert binom.cdf(high, 10000, p) - binom.cdf(low - 1, 10000, p) >= 0.95
        assert result["mc95_pp"][PRIMARY]["qwen"][j] == ordered[[low - 1, high]].tolist()


def test_weighted_macro_draws_preserve_strata_and_writer_coupling():
    # Nonconstant task sizes and two point distributions per stratum.
    hist = {
        task: [[60, 60, 60, 60, 1], [-60, 0, -60, 0, j + 2]] for j, task in enumerate(public.PUBLIC)
    }
    report = public.replay(hist)
    rng = np.random.default_rng(730110)
    draws = np.zeros(10000)
    var = 0.0
    for j in range(5):
        n = j + 3
        p = 1 / n
        counts = rng.multinomial(n, [1 - p, p], size=10000)
        draws += 10 * (counts[:, 1] - counts[:, 0]) / n
        var += 100**2 * p * (1 - p) / (25 * n)
    limits = np.percentile(draws, [2.5, 97.5])
    suite = report["five_task"]
    np.testing.assert_allclose(suite[PRIMARY]["equal_writers"][1:], limits, rtol=0, atol=1e-12)
    assert suite["exact_bootstrap_se_pp"][PRIMARY]["equal_writers"] == pytest.approx(sqrt(var))
    assert report == public.replay(dict(reversed(hist.items())))


def test_standalone_cli_and_duplicate_keys(monkeypatch, capsys):
    hist = public.make(_opposed())
    monkeypatch.setattr("sys.argv", ["public_check", "invented.json"])
    monkeypatch.setattr(public.Path, "read_text", lambda *args, **kwargs: json.dumps(hist))
    public.main()
    assert json.loads(capsys.readouterr().out) == public.replay(hist)
    monkeypatch.setattr(public.Path, "read_text", lambda *args, **kwargs: '{"boolq":[],"boolq":[]}')
    with pytest.raises(ValueError, match="Repeated"):
        public.main()


def test_missing_pairs_reused_source_and_corrupt_votes():
    rows = _opposed()
    for error in (
        rows[:-1],
        rows + rows[-1:],
        [dict(rows[0], label=True), *rows[1:]],
        [dict(rows[0], writer="unknown"), *rows[1:]],
        [dict(rows[0], blind=[0, 0, 0]), *rows[1:]],
        [dict(rows[0], drafts=[None] * 6), *rows[1:]],
        [dict(rows[0], id=rows[-1]["id"]), *rows[1:]],
        [dict(rows[0], group=rows[-1]["group"]), *rows[1:]],
        [dict(rows[0], corpus="new"), *rows[1:]],
    ):
        with pytest.raises(ValueError):
            public.make(error)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"stints": [[0, 0, 0, 0, 2]]},
        {"by_task": {}},
        {"boolq": []},
        {"boolq": [[0, 0, 0, 0, 1]]},
        {"boolq": [[0, 0, 0, 0, 0]]},
        {"boolq": [[0, 0, 0, 0, 2], [0, 0, 0, 0, 3]]},
        {"semtab": [[0, 0, 0, 0, 801]]},
        {"boolq": [[0, 0, 0, 0, 2, "private"]]},
        {"boolq": [[False, 0, 0, 0, 2]]},
        {"boolq": [[0, 0, 0, 0, 2.0]]},
        {"boolq": [[120, 0, 0, 0, 2]]},
        {"boolq": [[1, 1, -1, -1, 2]]},
    ],
)
def test_reject_invalid_histogram(bad):
    with pytest.raises(ValueError):
        public.replay(bad)
