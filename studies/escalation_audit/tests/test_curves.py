"""No case data. Tests ensure the displayed errors carry the right denominators."""

from statistics import NormalDist

import numpy as np
import pytest

from studies.escalation_audit import curves, figures


def test_probability_and_charges():
    rows = figures.data("curves/points")
    for r in rows:
        assert sum(
            float(r[k]) for k in ("correct", "wrong", "inconclusive")
        ) == pytest.approx(1, abs=2e-11)
        assert float(r["units"]) == pytest.approx(
            0.01 * float(r["calls"]) + float(r["labels"])
        )
        assert float(r["labels"]) >= float(r["extra"]) >= 0
        x = float(r["calls"] if r["basis"] == "calls" else r["units"])
        assert x <= int(r["budget"]) + 1e-7 < x * (1 + 1 / int(r["n"])) + 2e-7
        if float(r["delta"]) == 0:
            assert float(r["correct"]) == 0
            assert float(r["wrong"]) <= 0.05
    for r in figures.data("curves/horizons"):
        if r["assumption"] == "normal":
            continue
        raw = figures.at(
            figures.data("simulations"),
            task=r["task"],
            design=r["design"],
            delta=r["delta"],
        )
        for name, src in zip(
            ("ok", "wrong", "inconclusive"),
            ("decisive", "wrong", "undecided"),
            strict=True,
        ):
            assert float(r["planned_" + name]) == pytest.approx(
                float(raw["exact_" + src]), abs=1e-9
            )


def test_envelope():
    rows = figures.data("curves/points")
    for basis in ("price", "calls"):
        for name in curves.DISPLAY:
            x, y = figures.trace(rows, name, basis, "inconclusive")
            assert np.all(np.diff(x) > 0)
            parts = [
                float(r["inconclusive"])
                for r in rows
                if r["basis"] == basis
                and r["design"] == name
                and int(r["budget"]) == x[0]
                and float(r["delta"]) != 0
            ]
            assert len(parts) == 4 and y[0] == max(parts)
            assert 0 <= y[-1] < y[0] <= 1


def test_normal_cutoff():
    z = NormalDist().inv_cdf(0.98)
    for d in (0.01, -0.01):
        ok, bad, _ = curves.assess(
            {"delta": d, "design": "pairs_fit", "coefficient": 1}, 10_000
        )
        assert ok == pytest.approx(NormalDist().cdf(1 - z))
        assert bad == pytest.approx(NormalDist().cdf(-1 - z))
