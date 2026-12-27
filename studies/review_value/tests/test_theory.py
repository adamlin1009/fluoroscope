"""Exhaustive small examples for theory.md. All fixtures are constructed here."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, permutations, product

import pytest

from studies.review_value.theory import Assignments, allocate, label_bounds


def dot(left, right):
    return sum(x * y for x, y in zip(left, right, strict=True))


def test_every_ternary_grid():
    # Code a vote as 0 for writer majority, 1 for its opposite and None for missing.
    routes = tuple(permutations(range(3)))
    support = set()
    complete = defaultdict(set)
    for grid in product((None, 0, 1), repeat=9):
        results = []
        for route in routes:
            votes = [grid[3 * row + col] for row, col in enumerate(route)]
            results.append(None if None in votes else int(sum(votes) >= 2))
        f, d = results.count(1), results.count(None)
        support.add((f, d))
        panel = Assignments(f, d)
        for label in (0, 1):
            gain = panel.gain(writer_wrong=bool(label))
            assert gain == Q(results.count(label), 6) - int(label == 0)
            # Every nonzero assignment effect for this input has the same sign.
            assert abs(gain) == Q(sum((int(x == label) - (1 - label)) ** 2 for x in results), 6)
            # Give a correct issued answer 1, a wrong one -3, and a deferral -2.
            change = results.count(label) - 3 * results.count(1 - label) - 2 * d
            change -= 6 * (1 if label == 0 else -3)
            assert change == (4 * f + d if label else -4 * f - 3 * d)

        # A flip needs two reversals in distinct rows and columns with valid completion.
        reversals = [divmod(i, 3) for i, vote in enumerate(grid) if vote == 1]
        possible = any(
            r != s and c != t and grid[3 * (3 - r - s) + (3 - c - t)] is not None
            for (r, c), (s, t) in combinations(reversals, 2)
        )
        assert (f > 0) == possible
        if None not in grid:
            complete[sum(grid)].add(f)

    assert support == {(f, d) for d in (0, 2, 3, 4, 5, 6) for f in range(7 - d)}
    assert [sorted(complete[t]) for t in range(10)] == [
        [0],
        [0],
        [0, 1],
        [0, 1, 2],
        [2, 3, 4],
        [2, 3, 4],
        [4, 5, 6],
        [5, 6],
        [6],
        [6],
    ]


def test_quota_and_tie_examples():
    # 13 valid cases out of 15 inputs. A three-way tie shares 0.3 selections.
    policy = allocate([3, 2, 2, 2] + [0] * 9, Q(13, 10))
    assert policy == (1, Q(1, 10), Q(1, 10), Q(1, 10)) + (0,) * 9
    assert sum(policy) / 15 == Q(13, 150)
    assert allocate([], 0) == ()
    assert allocate([1, 2, -1], 2, costs=[2, 4, 1]) == (Q(1, 3), Q(1, 3), 0)
    assert allocate([0, -1], 2) == (1, 1)
    assert allocate([0, -1], 2, at_most=True) == (0, 0)


def test_cost_threshold_against_all_vertices():
    # At a vertex of the box sliced by one budget, at most one coordinate is fractional.
    for costs in ((1, 1, 1), (1, 2, 3)):
        for half_units in range(2 * sum(costs) + 1):
            budget = Q(half_units, 2)
            corners = set(product((0, 1), repeat=3))
            vertices = {v for v in corners if dot(costs, v) <= budget}
            for v in corners:
                for i, c in enumerate(costs):
                    fraction = v[i] + (budget - dot(costs, v)) / c
                    if 0 <= fraction <= 1:
                        vertices.add(v[:i] + (fraction,) + v[i + 1 :])
            for gains in product((-1, 0, 1), repeat=3):
                for cap in (False, True):
                    chosen = allocate(gains, budget, costs=costs, at_most=cap)
                    assert all(0 <= p <= 1 for p in chosen)
                    assert dot(costs, chosen) <= budget
                    assert cap or dot(costs, chosen) == budget
                    assert dot(gains, chosen) == max(
                        dot(gains, v) for v in vertices if cap or dot(costs, v) == budget
                    )


def test_all_quotas_order_criterion_and_regret():
    for risk in product((0, Q(1, 2), 1), repeat=3):
        for panel_loss in product((0, Q(1, 2), 1), repeat=3):
            gain = tuple(r - loss for r, loss in zip(risk, panel_loss, strict=True))
            ordered = all(
                risk[i] > risk[j] or gain[i] <= gain[j] for i, j in permutations(range(3), 2)
            )
            optimal = True
            for step in range(1, 6):
                budget = Q(step, 2)
                best = allocate(gain, budget)
                baseline = allocate(risk, budget)
                diff = [a - b for a, b in zip(best, baseline, strict=True)]
                regret = dot(diff, gain)
                threshold = sorted(gain, reverse=True)[(step - 1) // 2]
                assert regret == sum(
                    abs(d * (g - threshold)) for d, g in zip(diff, gain, strict=True)
                )
                assert 0 <= regret <= dot(list(map(abs, diff)), panel_loss)
                assert regret**2 <= 2 * min(budget, 3 - budget) * dot(panel_loss, panel_loss)
                optimal &= regret == 0
            assert optimal == ordered


def test_unanimous_counterexample():
    # Rows are (errors, corrections, spoils, deferrals on correct answers) per 100.
    rows = [(40, 16, 14, 4), (20, 12, 1, 1)]
    risks = [Q(row[0], 100) for row in rows]
    corrections = [Q(row[1], 100) for row in rows]
    gains = [Q(c - s - lost, 100) for _, c, s, lost in rows]
    assert gains == [Q(-2, 100), Q(10, 100)]
    risk = allocate(risks, Q(1, 5))
    assert risk == allocate(corrections, Q(1, 5))
    value = allocate(gains, Q(1, 5))
    assert dot(risk, gains) / 2 == Q(-2, 1000)
    assert dot(value, gains) / 2 == Q(10, 1000)
    assert dot((Q(1, 10), Q(1, 10)), gains) / 2 == Q(4, 1000)


@pytest.mark.parametrize("budget", [Q(4, 5), 2, 3])
def test_displacement_and_conditional_transition_decompositions(budget):
    split = (1, 1, 0, 0, 0, 0, 0, 0)
    errors = (1, 0, 1, 1, 0, 0, 0, 0)
    flips = (5, 2, 0, 2, 1, 4, 0, 0)
    deferrals = (0, 2, 3, 0, 0, 2, 0, 6)
    gains = [
        Assignments(f, d).gain(writer_wrong=bool(e))
        for f, d, e in zip(flips, deferrals, errors, strict=True)
    ]
    policy = allocate([4, 0, 2, 8, 8, 1, 3, 0], budget)
    baseline = allocate(split, budget)
    h = [x - y for x, y in zip(policy, baseline, strict=True)]
    observed = dot(h, gains)
    displaced = -dot(h, split)
    assert displaced >= 0
    split_mean, unanimous_mean = sum(gains[:2]) / 2, sum(gains[2:]) / 6
    within = sum(
        a * (g - (split_mean if s else unanimous_mean))
        for a, g, s in zip(policy, gains, split, strict=True)
    )
    assert observed == within + displaced * (unanimous_mean - split_mean)

    alpha = Q(dot(flips, errors), 6 * sum(errors))
    losses = sum(f + d for e, f, d in zip(errors, flips, deferrals, strict=True) if not e)
    beta = Q(losses, 6 * errors.count(0))
    residual = [
        Q(f, 6) - alpha if e else beta - Q(f + d, 6)
        for e, f, d in zip(errors, flips, deferrals, strict=True)
    ]
    assert sum(residual) == dot(errors, residual) == 0
    assert observed == (alpha + beta) * dot(h, errors) + dot(h, residual)


def test_label_extrema_against_every_error_vector():
    grids = [Assignments(f, d) for f, d in [(1, 0), (4, 2), (6, 0), (0, 3), (0, 0)]]
    for weights in [(1,) * 5, (Q(-1, 5), Q(3, 5), 0, Q(-2, 5), 0)]:
        by_count = defaultdict(list)
        for errors in product((False, True), repeat=len(grids)):
            changes = [g.gain(writer_wrong=e) for g, e in zip(grids, errors, strict=True)]
            by_count[sum(errors)].append(dot(weights, changes))
        for k, values in by_count.items():
            assert label_bounds(grids, weights, k) == (min(values), max(values))


def test_sharp_marginal_limits_and_flip_criterion():
    # Each row's six assignments agree. Count outcomes across four equal-weight cases.
    by_margins = defaultdict(set)
    for answers in product((0, 1, None), repeat=4):
        for labels in product((0, 1), repeat=4):
            pairs = list(zip(answers, labels, strict=True))
            change = sum(a == y for a, y in pairs) - labels.count(0)
            flips, deferred = answers.count(1), answers.count(None)
            by_margins[sum(labels), flips, deferred].add(change)
            corrections = pairs.count((1, 1))
            losses = pairs.count((None, 0))
            assert (change > 0) == (2 * corrections > flips + losses)

    for (wrong, flipped, deferred), changes in by_margins.items():
        assert min(changes) == max(0, wrong + flipped - 4) - min(4 - wrong, flipped + deferred)
        assert max(changes) == min(wrong, flipped) - max(0, flipped + deferred - wrong)


def test_reject_impossible_inputs():
    for counts in [(-1, 2), (0, 1), (5, 3), (1.0, 2)]:
        with pytest.raises(ValueError):
            Assignments(*counts)
    for invalid in [-1, 3, True, 0.2]:
        with pytest.raises(ValueError):
            allocate([0, 1], invalid)
    for prices in [(1, 0), (-1, 1), (1,)]:
        with pytest.raises(ValueError):
            allocate([0, 1], 1, costs=prices)
    with pytest.raises(ValueError):
        label_bounds([Assignments(0, 0)], [1], 2)
    with pytest.raises(ValueError):
        label_bounds([Assignments(0, 0)], [], 0)
