"""Independent tail, classification and price checks for the optional proposal."""

from math import comb

import numpy as np
import pytest
from scipy.special import betainc
from scipy.stats import binom

from studies.escalation_audit import prospective as p


def test_rule_direct():
    # Exact integration on a small horizon by summing ternary probabilities.
    n = 17
    for delta, q in [(0.10, 0.3), (-0.05, 0.2), (0.0, 0.4)]:
        counts = np.zeros(3)
        for m in range(n + 1):
            for k in range(m + 1):
                pos = q / 2 + delta / 4
                prob = (
                    comb(n, m)
                    * comb(m, k)
                    * (1 - q) ** (n - m)
                    * pos**k
                    * (q - pos) ** (m - k)
                )
                lo, hi = p.interval(k, m, n)
                ix = (
                    0
                    if (lo > 0 and delta > 0) or (hi < 0 and delta < 0)
                    else 1
                    if lo > 0 or hi < 0
                    else 2
                )
                counts[ix] += prob
        np.testing.assert_allclose(p.operating(n, delta, q), counts, atol=2e-13)
    assert p.interval(0, 0, n)[0] < 0 < p.interval(0, 0, n)[1]
    assert p.interval(n, n, n)[1] == 1
    with pytest.raises(ValueError):
        p.operating(5, 0.01, 0.001)


def test_envelope_with_alternate_tails():
    c = p.boundaries(p.N)
    rows = list(p.lower())
    assert rows[0]["low"] == 0.005 and rows[-1]["high"] == 0.05
    assert min(r["guarantee"] for r in rows) > 0.937
    for r in rows:
        x = np.arange(r["min_m"], r["max_m"] + 1)
        k = c[x]
        # Binomial tail via regularized incomplete beta, independent of cutoff search.
        assert np.max(betainc(k, 1 + x - k, 0.5)) < p.TAIL / 2
        assert np.min(betainc(k - 1, 2 + x - k, 0.5)) >= p.TAIL / 2
        assert 0.998 * np.min(betainc(k, 1 + x - k, r["p_min"])) == pytest.approx(
            r["guarantee"]
        )
        assert binom.cdf(x[0] - 1, p.N, r["low"]) <= 0.001
        assert binom.sf(x[-1], p.N, r["high"]) <= 0.001
    k, _ = p.screen()
    assert k == 34 and binom.cdf(k, 1000, 0.05) <= 0.01 < binom.cdf(k + 1, 1000, 0.05)


def test_costs_and_scenarios():
    rows = [r for r in p.costing() if r["tokens_s"] == 500]
    assert sum(r["calls"] for r in rows) == 400000
    assert sum(r["annotation_hours"] for r in rows) == 9240
    assert max(r["compute"] - r["compute_limit"] for r in rows) < 0
    assert (
        sum(r["compute_limit"] + r["annotation_limit"] for r in rows) + 120 * 45
        == 422400
    )
    assert all(r["eligible"] <= 0.90 * r["screened_limit"] for r in rows)
    assert p.allowance(225000)["correct"] > 0.9
    assert p.allowance(140000)["correct"] < 0.8


def test_stage_joint_bound_includes_the_gate_and_dropout():
    k, first_fail = p.futility()
    assert k == 67 and first_fail > 0.05
    assert binom.sf(k, 1000, 0.05) <= 0.01 < binom.sf(k - 1, 1000, 0.05)
    low = min(x["guarantee"] for x in p.lower())
    rows = [r for r in p.recruitment(low) if r["attrition"] == 0.1]
    bad, good = rows
    assert bad["both_lower"] == 0
    assert good["both_lower"] > 0.85
    keep = binom.sf(999, 1160, 0.9) * binom.sf(31999, 35800, 0.9)
    compare = [
        r
        for r in p.power()
        if abs(r["target"]) == 0.01 and 0.005 <= r["activity"] <= 0.05
    ]
    assert (
        min((r["pilot_and_correct"] * keep) ** 2 for r in compare) >= good["both_lower"]
    )
    assert min(r["rejected_and_correct"] for r in compare) < 0.01
