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
