"""Finite examples and independent algebraic checks of the odd-panel bound."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path

import pytest

from fluoroscope.order_limits import (
    bound_rows,
    check_rows,
    count_certificate,
    profile_seven,
    proper_limit,
    reversal_limit,
)


@pytest.mark.parametrize("n,gap", [(3, F(1, 4)), (5, F(5, 17)), (7, F(35, 108))])
def test_exact_extreme(n, gap):
    p = F(3, 4)
    a, b, u, w, z = check_rows(n, p, bound_rows(n, p), full_profile=n < 7)
    assert w == 0 and 0 < z < u
    assert b - a == gap == reversal_limit(n, p)
    assert count_certificate(n) > 0


def test_all_accuracy_regions():
    for n in (3, 5, 7, 9):
        m = n // 2
        edge = F(m * m + 5 * m + 3, 2 * n * (m + 2))
        for p in (F(0), edge / 2, edge, F(1, 2), 1 - edge, 1 - edge / 2, F(1)):
            a, b, *_ = check_rows(n, p, bound_rows(n, p))
            assert b - a == reversal_limit(n, p) == reversal_limit(n, 1 - p)
        assert reversal_limit(n, edge) == F(1, 2)
    assert sum(count_certificate(n) for n in range(3, 52, 2)) == 170700


def test_profile_restriction():
    a, b, *_ = check_rows(7, F(3, 4), profile_seven(), full_profile=True)
    assert b - a == F(21, 68) < reversal_limit(7)
    with pytest.raises(ArithmeticError, match="confidence"):
        check_rows(7, F(3, 4), bound_rows(7), full_profile=True)


def test_full_lp_from_response_bits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_order_limits as verify

    # This test changes the underlying accuracies relative to the displayed examples.
    for n, p in product((3, 5, 7), (F(1, 2), F(1, 10), F(8, 9))):
        assert verify.optimize([p] * n, n // 2, "pairs") == pytest.approx(
            float(reversal_limit(n, p)), abs=1e-8
        )
    p = [F(4, 5), F(1, 2), F(2, 5), F(1, 3), F(9, 10)]
    assert verify.optimize(p, 1, "proper") == pytest.approx(
        float(proper_limit(p)), abs=1e-8
    )


def test_invalid_design():
    for n in (1, 2, 4, 10):
        with pytest.raises(ValueError):
            reversal_limit(n)
    for p in (F(-1, 4), F(5, 4)):
        with pytest.raises(ValueError):
            bound_rows(3, p)
        with pytest.raises(ValueError):
            proper_limit([p, F(1, 2), F(1, 2)])
    with pytest.raises(ValueError, match="Impossible"):
        check_rows(3, F(1, 2), {(5, 2, 1, 1): F(1)})
