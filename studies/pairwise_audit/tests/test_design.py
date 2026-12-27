"""Compare integer tensor calculations to direct majority and agreement decisions."""

from itertools import product
import numpy as np
import pytest

from studies.pairwise_audit.design import (
    A,
    B,
    C,
    E,
    F,
    U,
    W,
    LATER,
    EARLIER,
    WEIGHTS,
    SLOTS,
    TOTAL,
    counts,
    index,
    exact,
    pair_action,
    tables,
    validate,
)
from studies.pairwise_audit.history import public_counts


def test_finite_census():
    audit = exact()
    assert audit["binary"] == 512
    assert audit["ternary"] == 19683
    assert audit["binary_counts_by_gap_in_ninths"] == dict(
        zip(map(str, range(-2, 3)), [36, 72, 296, 72, 36], strict=True)
    )
    assert audit["violations_if_binary_identity_misapplied"] == 11448
    assert audit["binary_missed"] == 144


def test_direct_recount_all_grids():
    """Independent products and row/slot counting, no vectorized scoring or weights."""
    book = counts()
    for i, grid in enumerate(tables().tolist()):
        h = [[0] * 5 for _ in range(4)]
        for s in product(range(3), repeat=3):
            p = [r[j] for r, j in zip(grid, s, strict=True)]
            v = F if 2 in p else int(p.count(1) < 2)
            which = [A]
            if len(set(s)) == 2:
                shared = sorted(s)[1]
                other = next(k for k in s if k != shared)
                which = [B, LATER if (other - shared) % 3 == 1 else EARLIER]
            for j in which:
                mult = 3 if j == B else 6
                h[j][v] += mult
                h[j][U] += mult * (v != F and len(set(p)) == 1)
                h[j][W] += mult * (p == [0] * 3)
        assert book[i, :4, :5].tolist() == h


def lookup(grid):
    return counts()[index(np.asarray(grid))][:, :5]


def test_copy_and_deferral():
    m = lookup([[1, 1, 0]] * 3)
    assert m[A].tolist() == [48, 6, 0, 18, 6]
    assert m[B].tolist() == [36, 18, 0, 18, 0]
    assert np.all(m[LATER] == m[EARLIER])
    assert (lookup([[2] * 3] * 3) == [0, 0, 54, 0, 0]).all()
    # A single constant row eliminates every contrast, not necessarily risk.
    t = lookup([[0] * 3, [0, 2, 1], [0, 1, 2]])
    assert (t[:5] == t[A]).all() and t[A, W] > 0
    assert (pair_action(np.array([[2] * 3] * 3)) == [0, 0, 54, 0, 0]).all()
    # A majority shift with equal issued mass and no unanimous error.
    fail = lookup([[2, 1, 1], [0, 1, 1], [0, 1, 1]])
    assert (fail[A] - fail[B]).tolist() == [6, -6, 0, -6, 0]


def test_sign_can_break_on_operational_mixtures():
    both = lookup([[1, 0, 0], [1, 0, 2], [1, 2, 0]]) + lookup([[1, 0, 0], [1, 0, 2], [0, 2, 1]])
    assert (both[A] - both[B]).tolist() == [6, -6, 0, 0, -3]
    assert both[A, U] == both[B, U] == 12


def test_reject_bad_laws_and_indices():
    w = WEIGHTS.copy()
    w[1, 0] += 1
    with pytest.raises(ValueError, match="mass"):
        validate(w)
    w[1, 1] -= 1
    with pytest.raises(ValueError, match="pair"):
        validate(w)
    for bad in [np.ones((3, 2)), np.ones((3, 3)) * 0.5, np.full((3, 3), -1)]:
        with pytest.raises(ValueError):
            index(bad)
    assert SLOTS.shape == (27, 3)
    assert TOTAL == 54 and (C, E, F) == (0, 1, 2)


@pytest.mark.parametrize(
    "task,n,changed,bounds,stress",
    [
        ("tabfact", 1647, 45, (23, 45), (-0.7792, -0.3896)),
        ("boolq", 1157, 5, (3, 5), (-0.0793, -0.0396)),
    ],
)
def test_old_released_deductions(task, n, changed, bounds, stress):
    x = public_counts(task)
    assert (x["complete"], x["moving"]) == (n, changed)
    assert (x["movers_lower"], x["movers_upper"]) == bounds
    assert (
        tuple(round(x[k], 4) for k in ("stress_delta_correct_pp", "stress_delta_unsafe_pp"))
        == stress
    )
