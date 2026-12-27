"""Synthetic audit. The tests never load prompts, observations or reference keys."""

from fractions import Fraction as F
from itertools import product
from math import prod

import pytest

if __package__:
    from . import oracle
else:
    import oracle


def case(drafts=(1, 0, 0), votes=None, *, label=1, blind=(0, 1, 0), pooled=1):
    return {
        "label": label,
        "drafts": drafts,
        "votes": [(1, 1, 1)] * 3 if votes is None else votes,
        "blind": blind,
        "pooled": pooled,
    }


def permanent(rows):
    """Ryser's inclusion-exclusion formula for the 3 × 3 assignment count."""
    full = prod(map(sum, rows))
    two = sum(prod(sum(row) - row[j] for row in rows) for j in range(3))
    one = sum(map(prod, zip(*rows, strict=True)))
    return full - two + one


def panel_counts(grid, label, count):
    """First count all valid panels. Then count correct pairs minus two triples."""
    valid = [[int(x is not None) for x in row] for row in grid]
    right = [[int(x == label) for x in row] for row in grid]
    pairs = sum(count(right[:i] + [valid[i]] + right[i + 1 :]) for i in range(3))
    correct = pairs - 2 * count(right)
    return correct, count(valid) - correct


def slots(rows):
    return prod(map(sum, rows))


def direct_rows(grid, label):
    good = [r for r in grid if None not in r]
    correct = sum(r.count(label) >= 2 for r in good)
    return correct, len(good) - correct


def test_every_partial_reader_grid_both_references():
    for cells in product((0, 1, None), repeat=9):
        grid = [cells[:3], cells[3:6], cells[6:]]
        columns = list(zip(*grid, strict=True))
        for y in (0, 1):
            truth = {
                "shared": (3, direct_rows(columns, y)),
                "distributed": (6, panel_counts(grid, y, permanent)),
                "iid": (27, panel_counts(grid, y, slots)),
                "one_reader": (3, direct_rows(grid, y)),
            }
            out = oracle.exact_policies(case(votes=grid, label=y), F(1, 3))
            for name, (n, (c, w)) in truth.items():
                assert out[name] == (F(c, n), F(w, n), F(n - c - w, n))
            assert out["adaptive"] == out["distributed"]


def test_missing_required_review_keeps_the_probability_mass():
    grid = [(None, 1, 1), (None, 1, 1), (1, 1, 1)]
    disputed = oracle.exact_policies(case(votes=grid), F(1, 4))
    assert disputed["shared"] == (F(2, 3), 0, F(1, 3))
    assert disputed["distributed"] == (F(1, 3), 0, F(2, 3))
    assert disputed["adaptive"] == disputed["distributed"]
    assert disputed["random"] == (F(1, 12), F(3, 4), F(1, 6))
    assert disputed["iid"] == (F(4, 9), 0, F(5, 9))
    unanimous = oracle.policies(case((0, 0, 0), grid), 0.25)
    assert unanimous["adaptive"] == (0.0, 1.0, 0.0)
    assert unanimous["random"] == tuple(map(float, disputed["random"]))


def test_missing_writer_blocks_only_assignments_that_require_it():
    row = case((1, None, 1), blind=(None, 1, 1))
    out = oracle.exact_policies(row, F(1, 2))
    for name in ("writer", "adaptive", "random", "distributed", "one_reader", "pooled"):
        assert out[name] == (0, 0, 1)
    assert out["gemma"] == (1, 0, 0)
    assert out["blind_panel"] == (0, 0, 1)
    assert out["copy"] == out["shared"] == (F(2, 3), 0, F(1, 3))
    assert out["iid"] == (F(8, 27), 0, F(19, 27))
    assert oracle.matched_rate([row, row]) == 0


def test_every_writer_and_blind_configuration_with_copying_reviewers():
    for drafts in product((0, 1, None), repeat=3):
        for y in (0, 1):
            row = case(drafts, [drafts] * 3, label=y, blind=drafts, pooled=None)
            out = oracle.exact_policies(row, F(2, 5))
            for name in (
                "adaptive",
                "random",
                "distributed",
                "blind_panel",
                "one_reader",
            ):
                assert out[name] == out["writer"]
            assert out["copy"] == out["shared"]
            assert out["pooled"] == (0, 0, 1)
            assert out["gemma"] == (
                drafts[1] == y,
                drafts[1] == 1 - y,
                drafts[1] is None,
            )
            assert all(sum(values) == 1 and min(values) >= 0 for values in out.values())


def test_trigger_identities_and_repeated_draws():
    # One profitable dispute, one harmful unanimity, one invalid triple,
    # one disputed case with deferrals, and repeated occurrences of an input.
    profitable = case()
    spoiled = case((1, 1, 1), [(0, 0, 0)] * 3)
    invalid = case((1, 1, None))
    loss = case((1, 1, 0), [(1, 1, None), (1, 1, 1), (1, 1, 1)])
    assert oracle.matched_rate([profitable, spoiled, invalid, loss]) == F(2, 3)
    rows = [profitable, spoiled, invalid, loss, spoiled, spoiled]
    rate = oracle.matched_rate(rows)
    assert rate == F(2, 5)
    scores = [oracle.exact_policies(row, rate) for row in rows]

    def correct(policy):
        return sum(s[policy][0] for s in scores) / len(rows)

    # Among valid cases, a dispute occurs with probability r. Only a dispute
    # contributes adaptive − writer. Only unanimity contributes adaptive − always.
    q = F(5, 6)
    disputed_value = (1 - F(1, 3)) / 2
    unanimous_value = -1
    adaptive = correct("adaptive")
    assert adaptive - correct("writer") == q * rate * disputed_value
    assert adaptive - correct("distributed") == -q * (1 - rate) * unanimous_value
    assert adaptive - correct("random") == q * rate * (1 - rate) * (
        disputed_value - unanimous_value
    )
    for rate in (0, 1):
        output = oracle.policies(loss, rate)
        assert output["random"] == output["distributed" if rate else "writer"]


def test_every_binary_response_to_controlled_advice():
    for cells in product((0, 1), repeat=6):
        signals = [cells[:2], cells[2:4], cells[4:]]
        for y in (0, 1):
            row = {"signals": signals, "label": y}
            for p in map(F, ("0", ".10", ".25", ".40", ".50", ".75", "1")):
                shared = separate = F(0)
                for pattern in product((0, 1), repeat=3):
                    count = sum(pattern)
                    if sum(signals[i][y ^ pattern[i]] == y for i in range(3)) >= 2:
                        separate += p**count * (1 - p) ** (3 - count)
                        shared += {0: 1 - p, 3: p}.get(count, 0)
                assert oracle.controlled(row, p) == (shared, separate)
    incomplete = {"signals": [(0, 1), (0, None), (1, 1)], "label": 1}
    assert oracle.controlled(incomplete, 0.25) is None


@pytest.mark.parametrize("r", [-0.1, 1.001, True, float("nan"), None])
def test_invalid_review_rates(r):
    with pytest.raises(ValueError):
        oracle.policies(case(), r)


@pytest.mark.parametrize(
    "change",
    [
        {"label": None},
        {"drafts": (1, 1)},
        {"blind": (1, False, 1)},
        {"votes": [(1, 0, 0)] * 2},
        {"votes": [(1, 0, -1)] * 3},
        {"pooled": "1"},
    ],
)
def test_reject_malformed_fields(change):
    with pytest.raises(ValueError):
        oracle.policies(case() | change, 0.5)
