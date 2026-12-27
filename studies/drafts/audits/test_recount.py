from fractions import Fraction
from itertools import product

from design import shift6
from recount import absolute


def test_recount():
    for pattern in product([0, 1], repeat=9):
        m = [pattern[0:3], pattern[3:6], pattern[6:9]]
        assert absolute(m) == (Fraction(abs(shift6(m)), 6), False)
    assert absolute([[None] * 3 for _ in range(3)]) == (Fraction(1, 3), True)
