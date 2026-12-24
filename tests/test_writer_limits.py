"""Arithmetic checks for docs/research/writer-design/limits.md. No model data."""

from fractions import Fraction
from itertools import product

SCORES = (-1, 0, 1)
# Include one cutoff above every score and all inclusive cutoffs at score atoms.
CUTOFFS = (*SCORES, 2)


def accepted(scores, cutoff):
    return sum(value >= cutoff for value in scores)


def test_lowest_accepted_truth_and_independent_cutoffs():
    for a, b, c, d in product(SCORES, repeat=4):
        truths, errors = (a, b), (c, d)
        for t in CUTOFFS:
            kept = [x for x in truths if x >= t]
            brute = min(
                accepted(errors, k) for k in CUTOFFS if accepted(truths, k) >= len(kept)
            )
            assert brute == (accepted(errors, min(kept)) if kept else 0)
    for u, v in product(CUTOFFS, repeat=2):
        cutoff, shift = Fraction(u + v, 2), Fraction(u - v, 2)
        assert all(
            (x >= u) == (x - shift >= cutoff) and (x >= v) == (x + shift >= cutoff)
            for x in SCORES
        )


def test_all_four_crossings_include_boundary_ties():
    for tc, tr, fc, fr in product(SCORES, repeat=4):
        for i in range(-6, 7):
            shift = Fraction(i, 4)
            tmin = min(tc - shift, tr + shift)
            fmax = max(fc - shift, fr + shift)
            predicted = (
                tc > fc
                and tr > fr
                and Fraction(fc - tr, 2) < shift < Fraction(tc - fr, 2)
            )
            assert predicted == (tmin > fmax)
    for tc, tr, fc, fr, lo, hi in [(5, -3, 3, -5, 3, 5), (1, 1, -1, -1, -1, 1)]:
        assert tc - fc == tr - fr == 2
        assert fc - tr == 2 * lo and tc - fr == 2 * hi


def test_signed_residues_require_all_nine_weights_equal():
    magnitudes = set(range(1, 10))
    # Each complement in range imposes an equality of the two weights.
    linked = {1}
    while True:
        more = linked | {m - g for m in (9, 10) for g in linked if m - g in magnitudes}
        if linked == more:
            break
        linked = more
    assert linked == magnitudes
    for m in (9, 10):
        assert sorted(g % m for g in magnitudes) == sorted(-g % m for g in magnitudes)
    assert len({(s * g % 9, s * g % 10) for g in magnitudes for s in (-1, 1)}) == 18
