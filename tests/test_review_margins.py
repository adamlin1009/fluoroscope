"""Check the prospective exclusion calculation, including its direction and size."""

import csv
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def lib():
    with pytest.MonkeyPatch.context() as m:
        m.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import review_margins

        yield review_margins


def test_no_discordance_and_extreme_counts(lib):
    assert lib.margin_limit(500, 0, 0) == pytest.approx(1 - 0.01 ** (1 / 500))
    assert lib.margin_limit(500, 500, 500) == 1
    assert lib.margin_limit(500, 500, 0) == 0
    for n in (1, 6, 12, 39):
        for x in range(n):
            for alpha in (0.01, 0.04):
                p = lib.upper(x, n, alpha)
                cdf = sum(
                    math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(x + 1)
                )
                assert cdf == pytest.approx(alpha, abs=1e-12)
    with pytest.raises(ValueError):
        lib.margin_limit(20, 4, 5)
    with pytest.raises(ValueError):
        lib.probability(50, 0.03, 0.01, 0.04)


def test_exhaustive_small_policy_comparisons(lib):
    n = 7
    q = Fraction(3, 5)
    tau = Fraction(2, 5)
    crit = lib.critical(n, np.arange(n + 1), float(tau))
    for m in range(n + 1):
        upper = lib.margin_limit(n, m, np.arange(m + 1))
        assert np.all(np.diff(upper) >= 0)
        np.testing.assert_array_equal(np.arange(m + 1) <= crit[m], upper < float(tau))
    # Enumerate agreement, panel-only success and member-only success.
    for delta in (0, Fraction(1, 10), tau):
        prob = (1 - q, (q + delta) / 2, (q - delta) / 2)
        observed = Fraction(0)
        for outcome in product(range(3), repeat=n):
            m = n - outcome.count(0)
            if outcome.count(1) <= crit[m]:
                observed += math.prod(prob[i] for i in outcome)
        assert 0 < observed < 1
        assert lib.probability(
            n, float(q), float(tau), float(delta), full=True
        ) == pytest.approx(float(observed), abs=1e-13)
        if delta == tau:
            assert observed <= Fraction(1, 20)


def test_boundary_error_and_published_grid(lib):
    folder = Path("docs/research/reviews/selection")
    with (folder / "margins.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    report = (folder / "margins.md").read_text()
    for row in rows:
        q = float(row["disagreement"])
        tau = float(row["margin_pp"]) / 100
        n = int(row["evaluation_cases"])
        actual = lib.probability(n, q, tau, full=True)
        previous = lib.probability(n - lib.GRID, q, tau, full=True)
        null = lib.probability(n, q, tau, tau, full=True)
        assert 0 <= null < 0.05
        assert previous < lib.GOAL <= actual
        for key, num in [
            ("previous_grid_power", previous),
            ("power", actual),
            ("false_exclusion_at_margin", null),
        ]:
            assert float(row[key]) == pytest.approx(num, abs=1e-11)
        assert int(row["all_five_pair_judgments"]) == (n + 600) * 5
        assert f"| {n:,} | {n * q:,.0f} | {int(row['p95_eval_labels']):,} |" in report
    for n, q in product([15, 100, 520], [0.02, 0.1, 0.3, 0.9, 1.0]):
        calculated = lib.probability(n, q, 0.02, 0.02, full=True)
        assert calculated <= 0.05
        assert calculated == pytest.approx(lib.probability(n, q, 0.02, 0.02), abs=1e-10)
