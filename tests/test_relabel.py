"""Acquisition and independent report checks without reading research scores."""

from io import StringIO
from itertools import product

import numpy as np
import pytest

from fluoroscope.relabel import exchange
from fluoroscope.relabel_report import verify_effects
from fluoroscope.score_scale import estimate


def test_exchange_is_an_involution_and_leaves_substrings_alone():
    text = "A over B. B=14, A=22. ABC A2 B_1."
    assert exchange(text) == "B over A. A=14, B=22. ABC A2 B_1."
    assert exchange(exchange(text)) == text


def test_independent_report_requires_every_cell_and_both_outcomes():
    fields = "pair,seed,truth,margin_nats,effect_pp\n"
    keys = product([1, 2], [22, 33], ["NO", "YES"])
    rows = [f"{p},{s},{t},-1,0\n" for p, s, t in keys]
    effects = (
        "scope,contrast," + fields + "".join("cell,A_minus_B," + row for row in rows)
    )
    audit = fields + "".join(rows[::-1])
    verify_effects(StringIO(effects), StringIO(audit))
    with pytest.raises(ValueError, match="Incomplete"):
        verify_effects(StringIO(effects), StringIO(fields + "".join(rows[:-1])))
    for change in ("-2,0", "-1,5"):
        with pytest.raises(ValueError, match="mismatch"):
            verify_effects(StringIO(effects), StringIO(audit.replace("-1,0", change)))


def test_affine_score_change_preserves_ratio_even_when_binary_gap_moves():
    # Shape is cell, arm, table, four cues and two neutral scores.
    balanced = np.array(
        [[1.0, -1.0, 2.0, -2.0, -2.0, 2.0], [1.0, -1.0, 1.0, -1.0, -1.0, 1.0]]
    )
    fits = np.stack([balanced, 2 * balanced + 3])[None]
    draws = np.array([[0, 1], [1, 1]])
    results = estimate(fits, draws, draws)
    for key in ("ratio_change", "residual_nats", "residual_pp"):
        np.testing.assert_allclose(results[key], 0)
    assert results["observed_pp"][0, 0] == -75
    assert results["affine_pp"][0, 0] == -75
    fits[:, 1, 1, 5] = fits[:, 1, 1, 4]
    invalid = estimate(fits, draws, draws)
    assert np.isfinite(invalid["ratio_change"][0, 0])
    assert np.isnan(invalid["ratio_change"][0, 1])
    assert np.isnan(invalid["affine_pp"][0, 1])
