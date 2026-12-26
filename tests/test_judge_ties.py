"""Independent checks of selection, query costs and conditioning on pilot draws."""

from dataclasses import fields
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def jt():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import judge_ties

        yield judge_ties


@pytest.mark.parametrize("uniform", [False, True])
def test_literal_winners(jt, uniform):
    from mono_query import VOTES, policy
    from mono_rules import BALLOTS, MONOTONE, positive_weights

    # An even division of votes, an informative majority and a strong member.
    channels = np.array([0, 1, 2, 5, 6, 7, 8, 9, 12, 14, 0, 6])
    refs = np.array([1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, -1])
    words = (BALLOTS[channels] > 0) @ (1 << np.arange(5))
    hist = np.bincount(np.r_[words, 31 - words, 0, 31], minlength=32)
    n = len(channels) + 1
    channels_1 = np.r_[channels + 1, 0][None, :]
    full = jt.totals(channels_1, np.r_[refs, 1][None, :])
    prices, cost = jt.costs(full[:, 0], n)
    everything, calls, _ = policy(hist[None, :])
    np.testing.assert_array_equal(prices, everything)
    weights = np.array([positive_weights(m) for m in MONOTONE])
    votes = np.sign(VOTES @ weights.T)
    score = (votes[words] == refs[:, None]).astype(int)
    widths = (np.sign(BALLOTS @ weights.T) > 0).sum(axis=0)
    np.testing.assert_array_equal(cost[:, :, jt.PATTERNS], calls + calls[:, :, ::-1])
    choice = np.array(list(combinations(range(len(channels)), 5)))
    m = jt.counts(channels, np.ones(len(channels)), choice).astype(int)
    d = jt.counts(channels, refs, choice).astype(int)
    p = jt.fit(m[None], d[None], prices, full, n, uniform)
    assert set(p.status.ravel()) == {0, 1, 2}
    for ix, idx in enumerate(choice):
        tally = score[idx].sum(axis=0)
        direct = (BALLOTS[channels] == refs[:, None]).astype(int)
        wins = direct[idx].sum(axis=0)
        assert np.array_equal(wins, tally[jt.SEATS])
        selected = np.flatnonzero(wins == wins.max())
        opt = np.flatnonzero(tally == tally.max())
        low = opt[prices[0, opt] == prices[0, opt].min()]
        for group, expected in [
            (p.eligible, opt),
            (p.single, selected),
            (p.weighted, opt[widths[opt] == widths[opt].min()]),
            (p.cheap, low[widths[low] == widths[low].min()]),
        ]:
            key = expected if uniform or group is p.eligible else expected[:1]
            np.testing.assert_array_equal(np.flatnonzero(group[0, ix]), key)
        other = direct[np.setdiff1d(np.arange(len(channels)), idx)]
        assert p.close[0, ix] == (np.ptp(wins) / len(idx) * len(channels) / n <= 0.10)
        assert p.remaining[0, ix] == (
            np.ptp(other.mean(axis=0)) * len(channels) / n <= 0.10
        )
    encoded = jt.pack(p)
    decoded = jt.unpack(encoded)
    for field in fields(p):
        np.testing.assert_array_equal(
            getattr(p, field.name), getattr(decoded, field.name)
        )
    encoded[0, 0, -1] = 3
    with pytest.raises(ValueError):
        jt.unpack(encoded)


def test_ten_point_cut_handles_unanimity(jt):
    # One error in ten prompts, two of which are contested.
    m = np.zeros((1, 1, 15), int)
    m[0, 0, :2] = 1
    d = m.copy()
    full = np.stack([m[:, 0], d[:, 0]], axis=1)
    for n in [9, 10, 11]:
        price, _ = jt.costs(full[:, 0], n)
        p = jt.fit(m, d, price, full, n, True)
        assert p.close.item() == (n >= 10)
        assert not p.remaining.item()
    with pytest.raises(ValueError):
        jt.fit(m, -d, price, full, n, True)
    with pytest.raises(ValueError):
        jt.fit(m, d * 0, price, full, n, True)


def test_original_pilot_decisions(jt):
    import mono_cost
    import mono_fit

    rng = np.random.default_rng(3342)
    vote = rng.integers(0, 15, size=160)
    win = rng.choice([-1, 1], size=160)
    all_labels = jt.totals(vote[None] + 1, win[None])
    price, _ = jt.costs(all_labels[:, 0], 200)
    ids = jt.samples(len(win), 25, 256, rng)
    m = jt.counts(vote, np.ones_like(win), ids).astype(int)
    d = jt.counts(vote, win, ids).astype(int)
    _, placebo = jt.placebos()
    masks = mono_fit.trial(vote, win, ids, placebo)
    raw, number = mono_cost.choose(d, price[0], masks)
    p = jt.fit(m[None], d[None], price, all_labels, 200, False)
    for i, a in [(0, p.weighted), (1, p.cheap)]:
        np.testing.assert_array_equal(raw[i], a[0].argmax(axis=1))
    np.testing.assert_array_equal(raw[2], np.where(p.status[0] == 2, raw[0], raw[4]))
    np.testing.assert_array_equal(raw[4], jt.SEATS[p.single[0].argmax(axis=1)])
    np.testing.assert_array_equal(p.eligible[0].sum(axis=1), number)
    np.testing.assert_array_equal(p.ridge[0], masks[5])


def test_refit_tracks_positions_and_their_multiplicity(jt):
    from tie_joint import audit

    rng = np.random.default_rng(2095)
    code = rng.integers(1, 16, size=(3, 25))
    signs = rng.choice([-1, 1], code.shape)
    code[:, 5:10], signs[:, 5:10] = code[:, :5], signs[:, :5]
    full = jt.totals(code, signs)
    m, d = audit(code, signs, rng, 8)
    for r in range(8):
        np.testing.assert_array_equal(m[:, r], full[:, 0])
        np.testing.assert_array_equal(d[:, r], full[:, 1])
    code[0, 0] = 0
    with pytest.raises(ValueError, match="Fewer than 25"):
        audit(code, signs, rng, 8)


def test_secondary_implementation_solver(jt):
    from check_judge_ties import VOTERS, ballot_table, cost_by_splits, functions
    from mono_query import policy, truth
    from mono_rules import MONOTONE

    direct, _ = functions()
    np.testing.assert_array_equal(direct.T, truth(MONOTONE))
    x = np.array([[0, 2, 1, 2, 0], [0, 2, 1, 0, 1]])
    freq = ballot_table(x)
    np.testing.assert_allclose(freq @ VOTERS, [0, 0.5, 1, 0.25, 0.5])
    rng = np.random.default_rng(329)
    hist = rng.integers(0, 15, size=(4, 32))
    freq = np.stack([ballot_table(rng.integers(0, 3, size=(30, 5))) for _ in hist])
    a, b = cost_by_splits(direct, hist, freq)
    c, counts, _ = policy(hist + hist[:, ::-1])
    np.testing.assert_array_equal(a, c)
    np.testing.assert_allclose(
        b, np.einsum("tmb,tb->tm", counts, (freq + freq[:, ::-1]) / 2)
    )


def test_unequal_strata_and_empty_groups(jt):
    import tie_evaluate as ev

    # Three close draws out of four on the first team, one on the second.
    # Majority is correct on the first team's evaluation, wrong on the second.
    m = np.zeros((2, 4, 15), int)
    m[:, :, 0] = 25
    diff = np.array([[1, 1, 1, 25], [1, 25, 25, 25]])
    d = m.copy()
    d[:, :, 0] = diff
    full = np.zeros((2, 2, 15), int)
    full[:, :, 0] = [50, 0]
    price, counts = jt.costs(full[:, 0], 50)
    p = jt.fit(m, d, price, full, 50, False)
    means = np.zeros((2, 32))
    means[:, 0] = [100, 0]
    means[:, 16] = 1  # Unanimous evaluation.
    sums = ev.reduce_draws(p, means, counts, 25, np.array([50, 50]))
    pooled = ev.aggregate(sums)
    assert pooled["all"]["majority"] == 50
    assert pooled["close"]["majority"] == 75
    assert pooled["wide"]["majority"] == 25
    assert pooled["close"]["effective"] == 1.6
    assert pooled["tied"]["fraction"] == 0
    assert np.isnan(pooled["tied"]["single"])
    assert ev.tidy(pooled["tied"])["single"] == ""
    # A pilot with no labels left has no estimates for either reserve group.
    p = jt.fit(
        m[:, :1], d[:, :1], price, np.stack([m[:, 0], d[:, 0]], axis=1), 25, False
    )
    sums = ev.reduce_draws(p, means, counts, 25, np.array([25, 25]))
    assert not sums[:, 6:, :].any()


def test_recover_refit_intervals_and_ceilings(jt):
    from committee_source import read
    from tie_joint import COUNT

    for src in jt.SOURCES:
        folder = jt.ROOT / "sensitivity" / src
        joint = {
            (r["budget"], r["group"], r["metric"]): r
            for r in read(folder / "joint.csv")
        }
        samples = read(folder / "draws.csv")
        gaps = {}
        for b in ["25", "all"]:
            v = [r for r in samples if r["budget"] == b and r["group"] == "all"]
            assert [int(r["rep"]) for r in v] == list(range(COUNT))
            assert min(int(r["min_eligible"]) for r in v) >= 25

            def vec(k, v=v):
                return np.array([float(r[k]) for r in v])

            gaps[b] = vec("cheap") - vec("single")
            rows = [
                ("cheap_vs_single", gaps[b]),
                ("cheap_vs_weighted_calls", vec("cheap_calls") - vec("weighted_calls")),
            ]
            if b == "25":
                rows.extend(
                    [
                        ("single_vs_" + k, vec("single") - vec(k))
                        for k in ("counts_size", "counts_ranks")
                    ]
                )
            for k, values in rows:
                row = joint[b, "all", k]
                np.testing.assert_allclose(
                    np.quantile(values, [0.025, 0.5, 0.975]),
                    [float(row[s]) for s in ("low", "median", "high")],
                    atol=1e-11,
                    rtol=0,
                )
        delta = gaps["all"] - gaps["25"]
        row = joint["all_minus_25", "all", "cheap_vs_single"]
        np.testing.assert_allclose(
            np.quantile(delta, [0.025, 0.5, 0.975]),
            [float(row[s]) for s in ("low", "median", "high")],
            atol=1e-11,
            rtol=0,
        )
        if src == "shp":
            empty = joint["all", "close", "cheap_vs_single"]
            assert empty["valid"] == "0" and not empty["low"] and not empty["point"]


def test_every_pilot_maximizer_has_a_call_floor(jt):
    from committee_source import read
    from tie_bounds import bounds, numeric

    table = read(jt.ROOT / "results/summary.csv")
    limits = read(jt.ROOT / "bounds/constraints.csv")
    for src in jt.SOURCES:
        for budget in map(str, jt.BUDGETS):
            rows = {
                r["group"]: numeric(r)
                for r in table
                if (r["source"], r["budget"]) == (src, budget)
            }
            actual = bounds(rows)
            expected = {
                r["bound"]: float(r["point"])
                for r in limits
                if (r["source"], r["budget"]) == (src, budget)
            }
            assert actual == pytest.approx(expected)
            assert actual["calls_at_least"] == pytest.approx(
                2 - rows["tied"]["fraction"] - rows["single_strict"]["fraction"]
            )
            assert actual["cheap_calls_above_minimum"] >= 0
            assert actual["highest_vs_single"] - actual[
                "lowest_vs_single"
            ] == pytest.approx(rows["all"]["best_erm"] - rows["all"]["worst_erm"])
            rows["all"]["cheap_calls"] = 1
            with pytest.raises(ArithmeticError):
                bounds(rows)


def test_replicate_omissions_report_zero_support(jt):
    from committee_source import read

    leave = read(jt.ROOT / "results/leave_out.csv")
    for src, namespaces in [("rb2", 11), ("shp", 6)]:
        selected = [
            r
            for r in leave
            if r["source"] == src and r["budget"] == "25" and r["group"] == "close"
        ]
        assert len(selected) == namespaces
        assert any(
            float(r["cheap_vs_single"]) < 0 for r in selected if r["support"] != "0"
        )
        for r in selected:
            assert (
                0
                <= float(r["effective"])
                <= float(r["support"]) + 1e-10
                <= float(r["teams"]) + 1e-10
            )
            if not float(r["support"]):
                assert r["cheap_vs_single"] == ""
