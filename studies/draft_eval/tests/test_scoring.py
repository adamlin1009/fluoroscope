"""Adversarial checks for operational decisions, estimators and the joint release gate."""

from copy import deepcopy
from itertools import product
from fractions import Fraction
import numpy as np
import pytest

from analysis import collapse_links, matched_adaptive
from allocation import B, draws, operational, interval, weights, effect_assessment
from mechanisms import matched
from policies import evaluate, IX, state
from join import align
from diagnostics import conflicting
from audits.cost_oracle import costs
from audits.oracle import policies, matched_rate, controlled
from prompts import parse
from rehearse import run


def fake(g, ds, grid=None):
    if grid is None:
        grid = [list(ds) for _ in range(3)]
    row = dict(
        id="k" + str(g),
        group=str(g),
        label=1,
        drafts=list(ds),
        votes=grid,
        pooled=1 if None not in ds else None,
        blind=[1, 0, 1],
        signals=[[0, 1]] * 3,
    )
    keys = [f"w{j}" for j in range(3)] + [f"{i}.blind" for i in range(3)] + ["pooled"]
    keys += [f"{i}.d{j}" for i, j in product(range(3), repeat=2) if ds[j] is not None]
    work = {k: [1, h % 3 == 0, 0, 12 + h, 5, 1 + h / 10] for h, k in enumerate(keys)}
    return row, work


def test_work_mass_mixture_for_every_writer_state():
    rows, work = zip(
        *(fake(i, d) for i, d in enumerate(product((None, 0, 1), repeat=3))), strict=True
    )
    a = evaluate(rows, work)
    rate = matched_rate(rows)
    assert rate == Fraction(6, 8)
    for i, (r, c) in enumerate(zip(rows, work, strict=True)):
        o = policies(r, rate)
        money = costs(r, c, rate)
        for k in a:
            np.testing.assert_allclose(a[k][i, :3], o[k])
            for col, v in money[k].items():
                assert a[k][i, IX[col]] == pytest.approx(v)


def test_preserve_missing_mass_and_marginal_costs():
    # A missing review must defer even when it cannot overturn the panel.
    grid = [[1, 1, 1], [1, None, 1], [1, 1, 1]]
    r, c = fake(0, [1, 0, 0], grid)
    rows = [r]
    a = evaluate(rows, [c])
    np.testing.assert_allclose(a["adaptive"][0, :3], [2 / 3, 0, 1 / 3])
    o = operational(rows, a, reps=12)
    assert o["width_from_unanswered"]["writer"] == pytest.approx([2 / 3, 1])
    assert o["width_from_unanswered"]["distributed"] == [0, 0]
    assert a["distributed"][0, IX["requests"]] == 6
    assert a["writer"][0, IX["requests"]] == 3
    r, c = fake(2, [0, None, 1])
    a = evaluate([r], [c])
    for k in ("pooled", "distributed", "adaptive", "random", "writer"):
        assert a[k][0, IX["requests"]] == 3 and a[k][0, 2] == 1
    assert a["iid"][0, 2] == pytest.approx(19 / 27)
    assert a["shared"][0, 2] == pytest.approx(1 / 3)
    assert a["shared"][0, IX["requests"]] == 3


def test_copying_is_no_adaptive_gain():
    rows, c = zip(fake(1, [1, 1, 0]), fake(2, [0, 1, 1]), fake(3, [0, 0, 0]), strict=True)
    a = evaluate(rows, c)
    assert a["distributed"][0, 0] > a["shared"][0, 0]
    np.testing.assert_allclose(a["writer"][:, :3], a["adaptive"][:, :3])
    np.testing.assert_allclose(a["writer"][:, :3], a["distributed"][:, :3])
    stat = operational(rows, a)
    assert stat["constant_difference"]["distributed"] and stat["independent_harm_floor"] < -0.5
    assert stat["adaptive_vs_writer"] == "inconclusive"


def test_refit_random_control_per_draw_and_subset():
    rows, c = zip(
        fake(1, [0, 0, 1], [[1] * 3] * 3),
        fake(2, [1, 1, 1], [[0] * 3] * 3),
        fake(3, [0, 0, 0]),
        fake(4, [1, 1, None]),
        strict=True,
    )
    a = evaluate(rows, c)
    w, _ = weights([r["group"] for r in rows], reps=85)
    mu, rates = draws(w, *state(rows), a)
    for i in range(len(w)):
        selected = np.repeat(np.arange(4), np.rint(4 * w[i]).astype(int))
        subset = [rows[j] for j in selected]
        rate = matched_rate(subset)
        assert rates[i] == pytest.approx(float(rate))
        expected = [policies(r, rate)["random"] for r in subset]
        np.testing.assert_allclose(np.mean(expected, 0), mu["random"][i, :3], atol=1e-12)
    match = matched_adaptive(rows, a, np.array([True, True, False, False]))
    assert match["random"]["estimate_rate"] == 0.5
    assert match["random"]["effect"]["gain_pp"] == pytest.approx(50)
    assert rates[0] == pytest.approx(1 / 3)


def test_null_and_threshold_behavior():
    props = interval([0.5, 1, np.nan, 0.2])
    assert props == dict(mean=0.5, low=None, high=None, defined=2)
    assert matched([])["gain_pp"] is None
    for value, desired in [
        (-0.005, "inconclusive"),
        (-0.005 + 2e-10, "above"),
        (-0.005 - 2e-10, "below"),
    ]:
        assert effect_assessment(interval([value] * (B + 1)), -0.005) == desired
    rows, c = zip(fake(1, [0, 1, 1]), fake(2, [0, 0, None]), strict=True)
    result = operational(rows, evaluate(rows, c))
    assert result["conditional_trigger"]["defined"] < B
    assert result["totals"]["writer"]["conditional"]["low"] is None
    assert result["comparisons"]["random"]["per_1000_extra_calls"]["defined"] == 0


def test_link_closure_and_direction():
    edges = [dict(left="a", right="b"), dict(left="c", right="b")]
    pair = collapse_links(["a", "b", "c", "d"], edges, [True, False, True, True])
    w, q = weights(["a", "c", "d"], pair, reps=50)
    assert q == 2
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    assert np.allclose(w.sum(1), 1)
    row, _ = fake(1, [0, 1, 1])
    for stable, delta in [(1, 3 / 16), (0, -3 / 16)]:
        row["signals"] = [[0, 1], [0, 1], [stable, stable]]
        common, independent = controlled(row, 0.25)
        assert independent - common == delta


def test_layout_conflicts_are_reported_without_reinterpretation():
    for text in ("VERDICT NO\nVERDICT **YES**", "**VERDICT** NO\n**VERDICT YES**"):
        assert parse(text) == 1 and conflicting(text)


def test_strict_key_prefix_and_order():
    first, _ = fake(1, [0, 1, 0])
    row = deepcopy(first)
    row.pop("label")

    def keys():
        yield dict(id=row["id"], label=1)
        pytest.fail("Read outside of evaluation prefix")

    assert align([row], [row], keys()) == [first]
    for key in (
        dict(id="bad", label=1),
        dict(id=row["id"], label=True),
        dict(id=row["id"], label=2),
    ):
        with pytest.raises(ValueError):
            align([row], [row], [key])
    with pytest.raises(ValueError):
        align([first], [row], keys())


def test_rehearse_complete_pipeline():
    out = run(dict(tabfact=31, boolq=22))
    for task, info in out["tasks"].items():
        assert info["checks"]["verified"] and 0 < info["complete"] < out["sizes"][task]
