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


def test_components_agree_with_direct_counts(bounds):
    import consensus_review_cost as cost

    from fluoroscope.consensus import global_weights

    # Every possible two-order table, two truth choices, one shared grouping.
    x = np.repeat(TABLES, 2, axis=0)
    y = np.tile([0, 1], len(TABLES))
    scores = events(x, y)
    weights = np.vstack([np.eye(7)[[0, 1, 4]], global_weights(x)])
    weights[-1, :4] = [0, 0.4, 0.6, 0]
    details = list(cost.components(x, y, np.arange(len(x)) // 4, weights))
    for i, j in cost.COMPARISONS[:3]:
        rows = [d for d in details if d["policy"] == i and d["comparator"] == j]
        assert len(rows) == 7
        total, *groups = rows
        assert sum(d["n"] for d in groups) == total["n"] == len(x)
        delta = weights[cost.METHODS.index(i)] - weights[cost.METHODS.index(j)]
        direct = delta @ scores.sum(0)[:, 1:] * [0.5, -0.5, -0.5]
        for k, v in zip(
            ("majority_correct_change", "extra_reviews", "avoided_wrong"),
            direct,
            strict=True,
        ):
            assert total[k] == pytest.approx(v)
            assert sum(d[k] for d in groups) == pytest.approx(v)


def test_secondary_contrasts_match_saved_policy_rates():
    def read(name):
        with (RECORD / name).open() as f:
            return list(csv.DictReader(f))

    raw = {(r["panel"], r["subset"], r["policy"]): r for r in read("policies.csv")}
    for r in read("review_cost.csv"):
        assert int(r["resamples"]) == 2000 and int(r["failed"]) == 0
        a, b = [raw[r["panel"], r["subset"], r[k]] for k in ["policy", "comparator"]]

        def diff(k, first=a, second=b):
            return float(first[k]) - float(second[k])

        expected = {
            "answered_pp": 100 * diff("majority_coverage"),
            "majority_pp": 100 * diff("majority_accuracy"),
            "extra_reviews_per_1000": -1000 * diff("unanimity"),
            "avoided_wrong_per_1000": -diff("wrong_per_1000"),
            "risk_pp": 100 * diff("risk"),
            "avoided_wrong_equalized_per_1000": -1000
            * diff("risk")
            * min(float(row["unanimity"]) for row in (a, b)),
        }
        assert float(r["point"]) == pytest.approx(expected[r["metric"]], abs=1e-10)
    for r in read("contributions.csv"):
        if r["stable"] != "total":
            continue
        a, b = [raw[r["panel"], "complete", r[k]] for k in ["policy", "comparator"]]
        for key, field, mult in [
            ("majority_accuracy", "majority_correct_change", 1),
            ("unanimity", "extra_reviews", -1),
            ("wrong_per_1000", "avoided_wrong", -0.001),
        ]:
            assert float(r[field]) == pytest.approx(
                int(r["n"]) * mult * (float(a[key]) - float(b[key])), abs=1e-10
            )
