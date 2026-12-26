"""Examples for five-member aggregation and the independent public score replay."""

import functools
from itertools import permutations
from pathlib import Path

import numpy as np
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


def test_exhaustive_cube_recovers_full_rule_set(source):
    import mono_rules as m

    masks = np.arange(32768)
    decisions = np.zeros((len(masks), 32), dtype=bool)
    for word in range(32):
        pos = [j for j in range(5) if word & (1 << j)]
        minority = (
            tuple(pos) if len(pos) < 3 else tuple(j for j in range(5) if j not in pos)
        )
        if not minority:
            decisions[:, word] = bool(pos)
        else:
            flip = (masks & (1 << m.GROUPS.index(minority))) != 0
            decisions[:, word] = (len(pos) >= 3) ^ flip
    assert np.array_equal(decisions, ~decisions[:, ::-1])
    ok = np.ones(len(masks), dtype=bool)
    for w in range(32):
        for j in range(5):
            ok &= ~decisions[:, w] | decisions[:, w | (1 << j)]
    assert np.array_equal(np.flatnonzero(ok), np.sort(m.MONOTONE))
    assert ok.sum() == 81
    for j, d in enumerate(m.IDENTITY):
        assert np.array_equal(decisions[d], (np.arange(32) & (1 << j)) > 0)
    assert np.array_equal(decisions[0], [w.bit_count() >= 3 for w in range(32)])


def test_preserve_rule_capacity_and_ties(source):
    import mono_rules as m

    perm, classes = m.placebos()
    assert perm.shape == (64, 10)
    for row in classes:
        assert len(set(row)) == 81
        assert set(m.SIX) <= set(row)
        for axis in (0, 1):
            assert np.array_equal(
                m.indicators(row).sum(axis=axis),
                m.indicators(m.MONOTONE).sum(axis=axis),
            )
    zero = np.zeros((64, 15))
    decision = m.train(zero, zero, classes)
    for name, act in decision.items():
        assert (act == (m.IDENTITY[0] if name == "single" else 0)).all()
    with pytest.raises(ValueError):
        m.scramble(list(range(9)))


def test_fits_against_direct_ballots(source):
    import mono_fit as fit
    import mono_rules as m

    rng = np.random.default_rng(97177)
    x = rng.choice([-1, 1], size=(41, 5))
    y = rng.choice([-1, 1], size=41)
    pat, sign = m.design(x, y)
    rev = m.design(-x, -y)
    assert np.array_equal(rev[0], pat) and np.array_equal(rev[1], sign)
    split = np.abs(x.sum(axis=1)) != 5
    v = x[split]
    label = y[split]
    majority = np.sign(v.sum(axis=1))
    ids = m.samples(len(v), 25, 128, rng)
    assert all(len(set(r)) == 25 for r in ids)
    _, alt = m.placebos()
    out = fit.trial(pat, sign, ids, alt)
    ballot = m.BALLOTS.astype(float)
    for i, s in enumerate(ids):
        xx, yy = v[s], label[s]
        baseline = (majority[s] == yy).sum()

        def wins(mask, s=s, yy=yy):
            flip = (mask & m.BITS[pat[s]]) > 0
            return np.count_nonzero((majority[s] == yy) ^ flip)

        for name, choices in (
            ("monotone", m.MONOTONE),
            ("scrambled", alt[i % 64]),
            ("six", m.SIX),
            ("single", m.IDENTITY),
        ):
            k = max(choices, key=wins)
            assert k == out[fit.METHODS.index(name), i]
        assert wins(out[1, i]) >= max(baseline, wins(out[0, i]), wins(out[2, i]))
        direct = np.linalg.solve(xx.T @ xx + np.eye(5), xx.T @ yy)
        expected = sum(2**j for j, u in enumerate(ballot) if u @ direct > 1e-8)
        assert expected == out[-1, i]
    with pytest.raises(ValueError):
        m.patterns(np.zeros((42, 5)))


def test_direct_pairwise_counts(source):
    import mono_evaluate as m
    from mono_rules import GROUPS, MONOTONE, indicators

    rng = np.random.default_rng(8202)
    scores = rng.normal(size=(20, 5, 4))
    truth = rng.integers(4, size=20)
    ballots = scores.argsort(axis=2).argsort(axis=2)
    votes = m.paired_votes(ballots, truth)
    base, g = m.decompose(votes)
    for mask in [0, *MONOTONE[::11], 32767, 567]:
        for i, (items, y) in enumerate(zip(scores, truth, strict=True)):
            wins = 0
            for j in range(4):
                if j == y:
                    continue
                pos = {k for k in range(5) if items[k, y] > items[k, j]}
                ok = len(pos) >= 3
                small = tuple(sorted(set(range(5)) - pos if ok else pos))
                if small:
                    ok ^= bool(mask & (1 << GROUPS.index(small)))
                wins += ok
            assert base[i] + g[i] @ indicators(mask) == pytest.approx(100 * wins / 3)
    assert np.all(m.normalize(np.ones_like(scores)) == 0)
    assert m.combined(np.ones_like(scores))[0].tolist() == [3, 2, 1, 0]
    offsets = rng.normal(size=(20, 5, 1))
    np.testing.assert_allclose(
        m.normalize(scores + offsets), m.normalize(scores), atol=1e-12
    )


def test_analytic_unrestricted_sample_against_subsets(source):
    from itertools import combinations

    from mono_evaluate import probabilities

    for b in (1, 2, 4, 7, 25):
        x = [1, -1, 1, 1, -1, -1, 1]
        sizes = [0] * 15
        wins = [0] * 15
        ids = [0, 0, 0, 1, 2, 2, 2]
        for i, s in zip(ids, x, strict=True):
            sizes[i] += 1
            wins[i] += s == 1
        plan = {
            "split": 7,
            "wins": " ".join(map(str, wins)),
            "counts": " ".join(map(str, sizes)),
        }
        samples = [
            np.bincount(
                [ids[j] for j in draw], weights=[x[j] for j in draw], minlength=15
            )
            > 0
            for draw in combinations(range(7), min(b, 7))
        ]
        np.testing.assert_allclose(probabilities(plan, b), np.mean(samples, axis=0))


def test_four_way_matches_independent_tournament(source):
    from mono_rules import GROUPS
    from mono_tournament import PAIRS, PROB, TIE, edge_patterns, outcomes

    rng = np.random.default_rng(102)
    v = rng.random((100, 5, 4)).argsort(axis=2)
    masks = np.array([0, 3, 8191, 12345, 32567, 32767], dtype=np.uint16)
    code = outcomes(masks, *edge_patterns(v))
    for i, ballots in enumerate(v):
        for k, m in enumerate(masks):
            wins = [0] * 4
            for a, b in PAIRS:
                side = tuple(np.flatnonzero(ballots[:, a] > ballots[:, b]))
                direct = len(side) >= 3
                minority = tuple(sorted(set(range(5)) - set(side))) if direct else side
                reverse = bool(minority and int(m) & (1 << GROUPS.index(minority)))
                wins[a if direct != reverse else b] += 1
            top = wins.count(max(wins))
            np.testing.assert_allclose(
                PROB[code[k, i]], [100 / top if w == max(wins) else 0 for w in wins]
            )
            assert TIE[code[k, i]] == 100 * (top > 1)
    assert np.allclose(PROB.sum(axis=1), 100)


def test_same_learned_rule_across_all_edges(source):
    from mono_rules import IDENTITY
    from mono_tournament import score_team

    rng = np.random.default_rng(103)
    z = rng.normal(size=(8, 5, 4))
    v = z.argsort(axis=2).argsort(axis=2)
    y = rng.integers(4, size=8)
    # The average over all five dictators is exactly a random single, including on cycles.
    hit, tie = score_team(v, y, z, np.tile(IDENTITY, (6, 1)))
    np.testing.assert_allclose(hit[:, 0], hit[:, 8])
    assert not tie[:, :6].any()


def test_joint_draws_uniform_without_replacement(source):
    from mono_joint import sample_positions

    rng = np.random.default_rng(489)
    sizes = np.array([0, 1, 3, 4, 7])
    result = sample_positions(sizes, rng, k=3, reps=20000)
    for i, n in enumerate(sizes):
        pos = result[i][result[i] < n]
        assert len(pos) == 20000 * min(3, n)
        assert (np.diff(np.sort(result[i], axis=1), axis=1) > 0).all()
        if n:
            np.testing.assert_allclose(
                np.bincount(pos) / len(pos), np.full(n, 1 / n), atol=0.006
            )


def test_joint_refit_matches_all_when_observed(source):
    from mono_joint import refit
    from mono_rules import MONOTONE, placebos

    _, perms = placebos()
    code = np.array([[0, 0, 0, 0, 0], [2, 2, 0, 1, 0], [5, 5, 5, 4, 3]])
    signs = np.array([[-1] * 5, [1, 1, 1, -1, -1], [1, -1, 1, -1, 1]])
    p = refit(code, signs, np.random.default_rng(121), perms, cap=7, reps=64)
    assert p.shape == (3, 6, 15)
    assert p[0, 0].sum() == 0
    assert p[1, 1, 1] == 1 and p[1, 1].sum() == 1
    assert p[2, 1, 2] == p[2, 1, 4] == 1 and p[2, 1].sum() == 2
    assert {sum(2**j * int(x) for j, x in enumerate(v)) for v in p[:, 0]} <= set(
        MONOTONE
    )


def test_exact_query_policy_and_lower_bounds(source):
    import mono_query as q
    from mono_rules import IDENTITY, MONOTONE

    rng = np.random.default_rng(312)
    words = np.array([[0] * 41, [31] * 41, rng.integers(0, 32, size=41)])
    freq = q.counts(words)
    value, table, plan = q.orders(freq)
    assert plan.shape == (3, 81, 243)
    assert (value[0, 0] == 3 * 82) and (value[1, 0] == 3 * 82)
    delegation = np.isin(MONOTONE, IDENTITY)
    for call in table.values():
        assert np.all(call[:, delegation, :] == 1)
        assert (call >= table["certificate"]).all()
    assert (table["rank"][:, 0, 0] == 3).all()
    assert (table["certificate"][:, 0] == 3).all()
    assert np.all(value <= (table["fixed"] * freq[:, None]).sum(axis=2))
    assert np.array_equal(q.ORDERS[0], np.arange(5))
    assert q.fixed().shape == (120, len(MONOTONE), 32)
    with pytest.raises(ValueError):
        q.simulate(np.full_like(plan, q.TERMINAL))


def test_query_against_recursion_without_pruning(source):
    import mono_query as q
    from mono_rules import MONOTONE

    hist = np.random.default_rng(401).integers(0, 11, size=(1, 32))
    exact, _, _ = q.policy(hist)
    for i in (0, 1, 3, 35, 70, 80):
        ans = q.truth(MONOTONE)[i]

        @functools.cache
        def best(words, ans=ans):
            if len({ans[w] for w in words}) == 1:
                return 0
            costs = []
            for k in range(5):
                left = tuple(w for w in words if not w & (1 << k))
                right = tuple(w for w in words if w & (1 << k))
                if left and right:
                    costs.append(best(left) + best(right))
            return sum(hist[0, w] for w in words) + min(costs)

        assert best(tuple(range(32))) == exact[0, i]


def test_cost_ties_and_matched_cardinality(source):
    from mono_cost import choose, matched
    from mono_query import counts, orders
    from mono_rules import IDENTITY, MONOTONE, empirical, indicators, placebos, shuffled

    rng = np.random.default_rng(54)
    cost = orders(counts(rng.integers(0, 32, size=(1, 50))))[0][0]
    margins = rng.integers(-2, 3, size=(128, 15)).astype(float)
    margins[0] = 0
    masks = np.zeros((6, len(margins)), dtype=int)
    masks[0] = empirical(margins, MONOTONE)
    masks[4] = IDENTITY[1]
    fits, num = choose(margins, cost, masks)
    assert num[0] == 81 and MONOTONE[fits[0, 0]] == 0
    assert MONOTONE[fits[1, 0]] == MONOTONE[fits[2, 0]] == IDENTITY[0]
    _, perm = placebos()
    direct, conditional = matched(margins, perm, fits[0])
    assert np.array_equal(direct, shuffled(margins, perm))
    for j, row in enumerate(margins):
        pool = perm[j % 64]
        k = int(masks[0, j]).bit_count()
        filtered = [x for x in pool if int(x).bit_count() == k]
        assert conditional[j] == max(
            filtered, key=lambda x, row=row: indicators(x) @ row
        )
        fit = indicators(MONOTONE) @ row
        assert fit[fits[1, j]] == fit.max()
        assert cost[fits[1, j]] == cost[fit == fit.max()].min()
    masks[0, 0] = 1
    with pytest.raises(ValueError):
        choose(margins, cost, masks)


def test_query_cost_symmetry_and_pair_contributions(source):
    from mono_cost import grouping, per_item

    rng = np.random.default_rng(100)
    ballots = rng.integers(0, 32, size=(18, 3))
    costs = rng.uniform(1, 5, size=(7, 32))
    assert np.allclose(per_item(costs, ballots), per_item(costs, 31 - ballots))
    delta = np.array([-1, 1, -2, 3, 0, 1])
    parts = grouping(
        delta, np.array([True, False] * 3), np.array([True] * 3 + [False] * 3)
    )
    assert parts[:, 0].sum() == 6 and parts[:, 1].sum() == 3 and parts[:, 2].sum() == 2
    assert parts[:, 3:].sum() == delta.sum()


def test_empirical_tie_probabilities_on_full_family(source):
    from mono_rules import MONOTONE, indicators
    from mono_support import BITS, ODDS, probabilities

    d = np.array(
        [[0] * 15, [1, -2, 3, 0, 0, 1, 0, -1, 0, 1, 2, -1, 0, 2, 1], [-1] * 15]
    )
    for rules in (np.arange(32768), MONOTONE):
        all_bits = indicators(rules)
        best = d @ all_bits.T
        mx = d @ BITS.T
        for odds in ODDS.values():
            out = probabilities(d, mx == mx.max(axis=1, keepdims=True), odds)
            check = out[int(len(rules) == 32768)]
            for i, x in enumerate(best):
                w = all_bits[x == x.max()]
                n = w.sum(axis=1)
                weights = odds ** (n - n.min())
                assert np.allclose(check[i], np.average(w, axis=0, weights=weights))


def test_split_evaluation_change_and_pilot_sacrifice(source):
    from mono_rules import BITS, MONOTONE, empirical, indicators
    from mono_support import breakdown, support

    rng = np.random.default_rng(143)
    n = rng.integers(0, 7, size=(64, 15))
    d = 2 * rng.binomial(n, 0.38) - n
    mono = empirical(d, MONOTONE)
    a = (d > 0) @ BITS
    pred, gain, cost = support(n, d, mono, a)
    truth = rng.integers(0, 2, size=(52, 15))
    effect = (2 * truth - 1).mean(axis=0) * 100 / 15
    changes = sum(breakdown(gain, cost, np.full(15, 100 / 15), effect).values())
    left = indicators(mono)[:, None, :] == truth
    right = indicators(a)[:, None, :] == truth
    assert (
        changes[1]
        == ((d * (d > 0)).sum(axis=1) - (d * indicators(mono)).sum(axis=1)).mean()
    )
    assert changes[3] == pytest.approx(100 * (left & ~right).mean())
    assert changes[4] == pytest.approx(100 * (~left & right).mean())
    assert (gain[:2].sum(axis=0) == pred["completed"] - pred["unrestricted"]).all()


def test_ceiling_probabilities_by_direct_subsets(source):
    from itertools import combinations

    from mono_limits import cell, distribution

    for pop in range(7):
        for n in range(pop + 1):
            for w in range(n + 1):
                for k in range(pop + 1):
                    law = distribution(pop, n, w, k)
                    exact = np.zeros_like(law)
                    for draw in combinations(range(pop), k):
                        exact[
                            cell(sum(i < n for i in draw), sum(i < w for i in draw))
                        ] += 1
                    np.testing.assert_allclose(law, exact / exact.sum())
    with pytest.raises(ValueError):
        distribution(10, 3, 4, 3)


def test_ceiling_over_shared_rule_not_independent_per_team(source):
    from itertools import product

    from mono_limits import feature, limit

    rng = np.random.default_rng(61)
    gains = rng.normal(size=(4, 2, 2, 3))
    pooled = gains.sum(axis=0)
    options = np.array(list(product([0, 1], repeat=6)))
    np.testing.assert_allclose(
        limit(pooled), (pooled.reshape(2, -1) @ options.T).max(axis=1)
    )
    assert (limit(pooled) < sum(limit(t) for t in gains)).all()
    assert feature((0, 2, 3, 7, 9), (1, 4)) == {
        "counts": (),
        "counts_size": (2,),
        "counts_seats": (1, 4),
        "counts_members": (2, 9),
    }


def test_limits_count_wins_without_marking_losses_as_invalid_labels(source):
    from mono_limits import weights

    code = np.array([0] * 13 + [1] * 12)
    sign = np.array([-1] * 10 + [1] * 11 + [-1] * 4)
    probs, n, w = weights(code, sign, 7)
    assert np.array_equal(probs[0], probs[1])
    assert (n[:, :2] == [13, 12]).all() and (w[:, :2] == [3, 8]).all()
    assert not w[:, 2:].any()


def test_direct_tallies_in_original_candidate_order(source):
    from mono_raw_check import decisions, direct_tally
    from mono_rules import IDENTITY

    rng = np.random.default_rng(33)
    order = rng.normal(size=(120, 5, 4)).argsort(axis=2)
    table = decisions()
    values = np.stack([IDENTITY, np.full(5, IDENTITY[3])])
    p, q = direct_tally(order, values, table)
    assert np.allclose(p[0], 100 * order[:, :, 0].mean(axis=1) / 3)
    assert np.allclose(q[0], 100 * (order[:, :, 0] == 3).mean(axis=1))
    assert np.allclose(p[1], 100 * order[:, 3, 0] / 3)
    assert np.allclose(q[1], 100 * (order[:, 3, 0] == 3))
    assert np.array_equal(table[:, ::-1], 1 - table)


def test_example_trees_preserve_cost_and_answer(source):
    from mono_query import counts, policy, truth
    from mono_rules import MONOTONE
    from mono_viewer import tree, validate

    hist = counts(np.array([[1, 2, 5, 9, 0, 2, 2]]))
    _, cost, plans = policy(hist)
    decisions = truth(MONOTONE)
    for i in range(len(MONOTONE)):
        validate(tree(plans[0, i], i), decisions[i], cost[0, i])
    with pytest.raises(ValueError):
        validate([0, [0, 1, 1], 1], decisions[0], cost[0, 0])


def test_every_rule_is_a_positive_weighted_vote(source):
    from mono_query import VOTES, truth
    from mono_rules import MONOTONE, positive_weights

    weights = np.stack([positive_weights(mask) for mask in MONOTONE])
    scores = weights @ VOTES.T
    assert weights.min() == 1 and weights.max() == 9
    assert (weights.sum(axis=1) % 2 == 1).all()
    assert (scores != 0).all()
    assert np.array_equal(scores > 0, truth(MONOTONE))
    with pytest.raises(ValueError):
        positive_weights(3)
