"""Check paired order-mixture limits on arbitrary finite tables and saved counts."""

import csv
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from fluoroscope.consensus import TABLES, events

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs/research/consensus"


@pytest.fixture(scope="module")
def bounds():
    with pytest.MonkeyPatch.context() as m:
        m.syspath_prepend(str(ROOT / "scripts"))
        import consensus_bounds

        yield consensus_bounds


def test_certificates_from_aggregate_counts(bounds):
    with (RECORD / "schedules.csv").open() as f:
        schedules = list(csv.DictReader(f))
    with (RECORD / "limits.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(schedules) == 8 and len(records) == 12
    for key, clipped, spread in [
        ("api", F(509, 55440), F(3, 385)),
        ("open", F(128977, 13627600), F(557, 68138)),
    ]:
        raw = [s for s in schedules if s["panel"] == key]
        assert [r["schedule"] for r in raw] == ["000", "001", "010", "011"]
        cols = ("orientations", "majority_correct", "unanimous", "unanimous_wrong")
        a = np.array([[int(r[k]) for k in cols] for r in raw])
        denom = int(a[0, 0])
        for eps in [F(0), F(1, 400), F(1)]:
            result = list(bounds.limits(a, eps))
            for r in result:
                assert {"panel": key, "n": str(denom // 2), **r} in records
            majority, joint = result
            assert F(joint["bound"]) == spread < F(1, 100)
            if eps == F(1, 400):
                assert F(majority["bound"]) == clipped < F(1, 100)
            # Sufficient by itself for the unconditional joint upper limit.
            weight = F(joint["dual_weight"])
            assert 0 <= weight <= 1
            scores = [int(y) + weight * int(x) for y, x in a[:, 1:3]]
            assert max(scores) - min(scores) == denom * spread


def test_unrestricted_and_tolerant_against_lp(bounds):
    rng = np.random.default_rng(892)
    tables = events(TABLES, np.zeros(64, dtype=int))[:, :4]
    # All identical schedules, a single informative case, asymmetric mixtures.
    for size in [1, 2, 3, 4, 7, 11, 17, 25, 50, 78]:
        a = tables[rng.integers(len(tables), size=size)].sum(axis=0)
        last = [F(0), F(0)]
        for eps in (F(0), F(1, 400), F(1, 8), F(1)):
            result = list(bounds.limits(a, eps))
            vals = [F(r["bound"]) for r in result]
            assert all(x <= y for x, y in zip(last, vals, strict=True))
            assert vals[1] <= vals[0]
            if not eps:
                assert vals[1] == vals[0]
            if eps == 1:
                assert vals[0] == F(int(np.ptp(a[:, 1])), 2 * size)
            last = vals
    for t in [tables[0], tables.sum(0)]:
        assert all(F(r["bound"]) == 0 for r in bounds.limits(t, F(0)))


def test_unsafe_bound_inputs(bounds):
    a = events(TABLES, np.zeros(64))[:, :4].sum(0)
    for bad in [a.astype(float), a[:3], -a, a * 0]:
        with pytest.raises(ValueError):
            list(bounds.limits(bad, F(0)))
    with pytest.raises(ValueError):
        list(bounds.limits(a, F(-1, 8)))
    a[2, 1] += 1
    with pytest.raises(ValueError, match="sum changed"):
        list(bounds.limits(a, F(0)))
