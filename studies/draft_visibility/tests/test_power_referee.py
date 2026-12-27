"""Independent moment and identification checks on invented laws."""

from fractions import Fraction
from itertools import product

import numpy as np

from studies.draft_visibility.power import T, X, probabilities


def test_source_residual_second_moment():
    for scale, effect in product((0.8, 1.2), (-0.05, 0, 0.05)):
        law = probabilities((0.06, 0.14, 0.15, 0.4, 0.35), scale, effect)
        m = 0.2 * scale
        joint = 0.4 * 0.06 * scale + 0.6 * 0.06 * 0.14 * scale**2
        np.testing.assert_allclose(
            [law @ T, law @ X, law @ (X - effect * T) ** 2],
            [m, effect * m, (0.15 - effect**2) * (m + 0.7 * joint)],
            atol=1e-14,
        )


def test_two_repeats_can_leave_the_signs_unidentified():
    # Fix pC = 1/2. Each latent mixture gives the same law on all 16 outcomes.
    def law(mixture):
        return tuple(
            sum(weight * p ** (a + b) * (1 - p) ** (2 - a - b) for weight, p in mixture) / 4
            for _, _, a, b in product((0, 1), repeat=4)
        )

    only_gains = [(Fraction(1, 2), Fraction(d, 100)) for d in (60, 80)]
    mixed = [(Fraction(4, 29), Fraction(45, 100)), (Fraction(25, 29), Fraction(74, 100))]
    assert law(only_gains) == law(mixed)
    assert sum(law(mixed)) == 1
    assert min(p for _, p in mixed) < Fraction(1, 2) < min(p for _, p in only_gains)
