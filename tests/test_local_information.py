"""Check that the local comparator can access exactly its stated information."""

from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def lib():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import info_math

        yield info_math


def test_all_votes_with_independent_ties(lib):
    from mono_rules import GROUPS

    x = np.array(list(product((0, 0.5, 1), repeat=5)))
    y = np.ones(len(x))
    keys, base, gain = lib.outcomes(x, y, np.arange(5)[None, :])
    assert len(np.unique(keys)) == 243
    for i, row in enumerate(x):
        choices = list(product(*[(0, 1) if b == 0.5 else (int(b),) for b in row]))
        changes = np.zeros(15)
        score = 0
        for votes in choices:
            winner = int(sum(votes) >= 3)
            score += winner
            dissent = tuple(j for j, b in enumerate(votes) if b != winner)
            if dissent:
                changes[GROUPS.index(dissent)] += 1 - 2 * winner
        assert base[i, 0] == 100 * score / len(choices)
        np.testing.assert_allclose(gain[i, 0], 100 * changes / len(choices))
    with pytest.raises(ValueError):
        lib.design(x, y, np.arange(5)[None, :])


def test_design_and_sampling(lib):
    rng = np.random.default_rng(501)
    y = rng.integers(2, size=101)
    x = rng.integers(2, size=(len(y), 7))
    teams = np.array(list(combinations(range(7), 5)))
    codes, signs = lib.design(x, y, teams)
    n, w = lib.totals(codes, signs)
    _, _, gain = lib.outcomes(x, y, teams)
    np.testing.assert_allclose((2 * w - n) * 100, gain.sum(axis=0))
    assert np.array_equal((codes == 0).sum(axis=1), len(y) - n.sum(axis=1))
    q = lib.law(n, w, len(y))
    np.testing.assert_allclose(q @ lib.N, 25 * n / n.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(q @ lib.W, 25 * w / n.sum(axis=1, keepdims=True))
    from mono_limits import distribution

    for i, v in enumerate(q[0]):
        np.testing.assert_allclose(
            v, distribution(int(n[0].sum()), int(n[0, i]), int(w[0, i])), atol=1e-13
        )
    with pytest.raises(ValueError):
        lib.law(n[:1] * 0, w[:1] * 0, len(y))


def test_shared_oracle_maximizes_only_once_per_cell(lib):
    q = np.zeros((2, 15, 351))
    q[:, :, 0] = 1
    g = np.zeros((2, 15))
    g[0, [0, 1, 5]] = [5, -4, 3]
    g[1, [0, 1, 5]] = [-1, 1, -5]
    levels = lib.ceilings(g, q)
    assert levels == {
        "counts": 0,
        "counts_size": 0.5,
        "counts_ranks": 2,
        "team_pattern": 4.5,
    }
    for k, v in lib.ceilings(np.stack([g] * 3), q).items():
        assert np.array_equal(v, [levels[k]] * 3)
    decisions = lib.local_actions(
        q, np.zeros((15, 351)), np.stack([np.ones(351), np.zeros(351)])
    )
    assert not decisions["unrestricted"].any()
    assert decisions["transfer_counts"][:, :5].all()
    assert not decisions["transfer_counts"][:, 5:].any()
    assert not decisions["transfer_rank"].any()


def test_namespaces_and_priority_are_distinct(lib):
    names = ["a/r", "a/z", "b/r", "c/r", "d/r", "e/r"]
    choices = lib.teams(names, names[::-1])
    np.testing.assert_array_equal(choices, [[5, 4, 3, 2, 0], [5, 4, 3, 2, 1]])
    with pytest.raises(ValueError):
        lib.teams(names, names[:-1])


def test_duplicate_post_and_word_order(lib):
    from committee_source import digest
    from info_source import references

    x = {
        "prompt": [{"role": "user", "content": "One post"}],
        "id": 3,
        "chosen": "one",
        "rejected": "two words",
        "subset": "group",
    }
    data, stats = references(
        [x, dict(x, id=1), dict(x, id=2, prompt=[{"role": "user", "content": "old"}])],
        {digest("old")},
    )
    assert list(data) == [1] and stats["repeat"] == 1 and stats["original"] == 1
    assert data[1]["words" + str(data[1]["answer"])] == 1
    assert data[1]["words" + str(1 - data[1]["answer"])] == 2


def test_permutation_neutral_vote_and_single(lib):
    from itertools import permutations

    from info_fit import MEMBER, B, distribution, trained
    from mono_rules import GROUPS

    rng = np.random.default_rng(123)
    sizes = rng.integers(0, 6, size=(18, 15))
    d = 2 * rng.binomial(sizes, 0.4) - sizes
    d[0] = 0
    same_ids = {entry: k for k, entry in enumerate(GROUPS)}
    avg, w, _ = trained(d, sizes)
    same = distribution(d)
    assert same[0, 0] == 1
    np.testing.assert_allclose(w @ B, avg[0])
    expected = 0
    for row, margin in zip(same, d, strict=True):
        total = B @ margin
        keep = np.flatnonzero(total == total.max())
        ids = keep[B[keep].sum(axis=1) == B[keep].sum(axis=1).min()]
        assert np.array_equal(ids, np.flatnonzero(row))
        assert np.allclose(row[ids], 1 / len(ids))
        value = MEMBER @ margin
        expected += MEMBER[value == value.max()].mean(axis=0)
    np.testing.assert_allclose(avg[1], expected / len(d))
    for order in permutations(range(5)):
        ix = [same_ids[tuple(sorted(order[i] for i in entry))] for entry in GROUPS]
        p, _, _ = trained(d[:, ix], sizes[:, ix])
        np.testing.assert_allclose(p[:2], avg[:2, ix], atol=1e-12)


def test_shared_draw_fixes_and_harms(lib):
    from info_fit import MEMBER, B, distribution, trained

    rng = np.random.default_rng(22)
    m = rng.integers(0, 4, size=(7, 15))
    d = 2 * rng.binomial(m, 0.5) - m
    result, _, edits = trained(d, m)
    np.testing.assert_allclose(edits[0] - edits[1], result[0] - result[1], atol=1e-12)
    direct = np.zeros_like(edits)
    for margin, q in zip(d, distribution(d), strict=True):
        gain = MEMBER @ margin
        best = MEMBER[gain == gain.max()]
        for single in best:
            for selected in np.flatnonzero(q):
                weight = q[selected] / len(best) / len(m)
                direct[0] += weight * (B[selected] > single)
                direct[1] += weight * (B[selected] < single)
    np.testing.assert_allclose(edits, direct)


def test_resampled_oracle_and_mc_bound(lib, monkeypatch):
    import math

    import info_evaluate as run
    from info_fit import DRAWS

    # When two equally likely posts favor different singletons the optimal
    # shared rule breaks even. Optimize anew when the posts are resampled.
    q = np.zeros((1, 15, 351))
    q[:, :, 0] = 1
    gain = np.zeros((2, 1, 15))
    gain[0, 0, 0] = 100
    gain[1, 0, 1] = -100
    case = np.full((2, len(run.SCORES)), 50.0)
    case[:, run.SCORES.index("majority")] = [0, 100]
    point = run.points(case.mean(axis=0), gain.mean(axis=0), q)
    assert point["counts_size"] == 50
    assert point["team_pattern"] == 100
    monkeypatch.setattr(run, "RESAMPLES", 303)
    lo, hi = run.bootstrap(case, gain, q)
    assert (lo[-3], hi[-3]) == (-50, 0)
    expected = math.sqrt(math.log(200) * 100**2 / (2 * DRAWS))
    assert run.radius(gain.mean(axis=0)) == pytest.approx(expected)
    assert run.radius(np.repeat(gain.mean(axis=0), 4, axis=0)) == pytest.approx(
        expected / 2
    )


def test_call_cost_and_resolution_on_tied_ballots(lib):
    from info_evaluate import costs, discordance
    from info_fit import MEMBER

    votes = np.array(list(product((0, 0.5, 1), repeat=5)))
    keys, _, _ = lib.outcomes(votes, np.ones(len(votes)), np.arange(5)[None])

    def encode(x):
        return " ".join(map(str, x))

    row = {
        "weighted_calls": encode(np.ones(32)),
        "maj_calls": encode((np.arange(32) % 2) + 3),
        "minority_only_weighted": encode(MEMBER[0] * (1 - MEMBER[1])),
        "minority_only_single": encode(MEMBER[1] * (1 - MEMBER[0])),
    }
    a, b = costs([row], keys)
    np.testing.assert_allclose(a, 1)
    np.testing.assert_allclose(b, 3.5)
    fix, harm = discordance(keys, [row])
    np.testing.assert_allclose(fix[:, 0], 100 * votes[:, 0] * (1 - votes[:, 1]))
    np.testing.assert_allclose(harm[:, 0], 100 * votes[:, 1] * (1 - votes[:, 0]))
    with pytest.raises(ValueError):
        costs([dict(row, weighted_calls=encode(np.zeros(32)))], keys)


def test_refit_uses_only_eligible_copies_and_same_audit(lib):
    from info_fit import trained
    from info_joint import joint, refit

    rng = np.random.default_rng(9)
    code = rng.integers(1, 16, size=(4, 25))
    sign = 2 * rng.integers(2, size=(4, 25)) - 1
    padded = np.pad(code, ((0, 0), (8, 1)))
    sg = np.pad(sign, ((0, 0), (8, 1)), constant_values=1)
    fit = refit(padded, sg, rng, draws=3)
    # With exactly 25 eligible slots every distinct copy must be present.
    n, w = lib.totals(code, sign)
    means, _, _ = trained(2 * w - n, n)
    for i, name in enumerate(("weighted", "single")):
        np.testing.assert_allclose(fit[name].mean(axis=0), means[i], atol=1e-12)
    with pytest.raises(ValueError, match="too few"):
        refit(code[:, 1:], sign[:, 1:], rng)
    result = joint(
        code,
        sign,
        np.zeros((11, len(code), 15)),
        (np.zeros((15, 351)), np.zeros((2, 351))),
        rng,
        replicates=7,
        draws=10,
    )
    assert len(result) == 7
    assert all(all(v == 0 for k, v in r.items() if k.startswith("vs_")) for r in result)


def test_upstream_shuffle_handles_repeated_text_and_catches_inversion(lib):
    from info_raw_check import match

    p = {
        "post_id": 2,
        "history": "topic",
        "domain": "x",
        "human_ref_A": "one",
        "human_ref_B": "two",
        "score_A": 9,
        "score_B": 3,
        "created_at_utc_A": 300,
        "created_at_utc_B": 150,
        "labels": 1,
    }
    r = {
        "prompt": [{"content": "topic"}],
        "chosen": "one",
        "rejected": "two",
        "subset": "x",
    }
    counts = match([p, dict(p, score_B=4)], [r])
    assert counts["x", "nonunique_text"] == counts["x", "exact"] == 1
    for changed in (
        dict(p, labels=0),
        dict(p, created_at_utc_A=100),
        dict(p, score_B=10),
    ):
        with pytest.raises(ValueError, match="conversion differs"):
            match([changed], [r])
    with pytest.raises(ValueError, match="number of original"):
        match([p, dict(p, post_id=3)], [r])


def test_direct_ballot_refit_agrees_with_pattern_fit(lib):
    from info_fit import MEMBER, trained
    from info_raw_check import frequencies, train

    rng = np.random.default_rng(472)
    ballots = rng.choice([-1, 1], (90, 5))
    d = ballots[np.ptp(ballots, axis=1) > 0]
    ids = np.stack([rng.choice(len(d), 25, replace=False) for _ in range(99)])
    rule, single = train(ballots, ids)
    labels = np.ones(len(d))
    code, sign = lib.design((d + 1) // 2, labels, np.arange(5)[None, :])
    count, win = lib.totals(code[0, ids], sign[0, ids])
    means, target, _ = trained(2 * win - count, count)
    np.testing.assert_allclose(rule, target, atol=1e-12)
    np.testing.assert_allclose(single @ MEMBER, means[1])
    np.testing.assert_allclose(frequencies(np.zeros((1, 5))), 1 / 32)


def test_decimal_vectors_are_checked_coordinate_by_coordinate(lib):
    from verify_audit_tables import close_decimal

    assert close_decimal("0.0 1.5 3.17", "1e-15 1.5 3.1700000001")
    for x in (
        "0.0 1.5",
        "0.0 1.5001 3.17",
        "0.0 nan 3.17",
        "0.0 1.5 3.17 ",
        "0 1.5 3.17",
    ):
        assert not close_decimal("0.0 1.5 3.17", x)
    assert not close_decimal("12 09", "12 9")


def test_deleting_nonpositive_entries_and_two_exact_examples(lib):
    from fractions import Fraction

    from info_theory import verify
    from mono_rules import MONOTONE, indicators

    # A rule that uses only pairs can drop any accepted pair and stay valid.
    # A delegating rule can drop its designated singleton and retain the star.
    for word in MONOTONE:
        flags = indicators(word)
        deletable = [
            i for i in np.flatnonzero(flags) if word ^ (1 << int(i)) in MONOTONE
        ]
        expected = flags[:5] if flags[:5].any() else flags
        assert deletable == list(np.flatnonzero(expected))
    assert verify() == {
        "one": (Fraction(16417, 16443), Fraction(259, 261), 1),
        "three": (Fraction(433, 435), Fraction(433, 435), Fraction(11, 15)),
    }


def test_asymmetric_pools_and_seven_seats(lib):
    from collections import Counter
    from fractions import Fraction

    from info_theory import contributions, minorities, seven
    from mono_rules import BALLOTS, MONOTONE, positive_weights

    assert seven() == Fraction(15, 63**2)
    patterns = minorities(5)
    core = {s for s in patterns if len(s & {0, 1, 2}) == 2}
    with pytest.raises(ValueError):
        contributions(5, {patterns[0]}, {}, {}, 0)
    with pytest.raises(ValueError):
        contributions(5, core | {frozenset([3, 4])}, {}, {}, 0)
    pilot = dict.fromkeys(patterns, 1)
    test = {frozenset([0, 1]): 1}
    assert contributions(5, core, pilot, test, 1) == (0, Fraction(14, 15))
    batch = [0, 0, 1, 4, 6, 7, 9, 11, 12, 12]
    items = [1, 2, 2, 3, 4, 5, 9, 10, 11, 13, 14, 14, 14]
    # Compare the general identity with full ERM on nonuniform, incomplete
    # pools including a pilot pattern with no test mass and vice versa.
    rules = BALLOTS @ np.stack([positive_weights(v) for v in MONOTONE]).T > 0
    counts = Counter(patterns[i] for i in batch)
    mass = Counter(patterns[i] for i in items)
    samples = np.array(list(combinations(batch, 3)))
    for ref in rules.T:
        a = {p for p, b in zip(patterns, ref, strict=True) if b}
        force, exception = contributions(5, a, counts, mass, 3)
        consistent = ((rules == ref[:, None])[samples]).all(axis=1)
        best = np.where(consistent, rules.sum(axis=0), 16).argmin(axis=1)
        hits = int((rules[items][:, best] == ref[items, None]).sum())
        states = Counter()
        for i in items:
            ns = (samples == i).sum(axis=1)
            for k, total in enumerate(np.bincount(ns)):
                states[len(patterns[i]), k, k * int(ref[i]), bool(ref[i])] += int(total)
        oracle = sum(
            max(states[l, n, w, False], states[l, n, w, True])
            for l, n, w in {x[:3] for x in states}
        )
        assert Fraction(hits - oracle, len(samples) * len(items)) == force - exception
