"""The exploratory estimates must recover the original signed block contrasts."""

import csv
from pathlib import Path
from statistics import fmean, stdev

import pytest


def test_crosscheck_paired_means_and_block_intervals(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from order_supplement import estimates

    results = root / "docs/research/order/results"
    with (results / "tables.csv").open() as f:
        tables = list(csv.DictReader(f))
    with (results / "effects.csv").open() as f:
        index = {
            (r["truth"], r["metric"], r["group"], r["position"], r["block"]): r
            for r in csv.DictReader(f)
        }
    rows = list(estimates(tables[::-1]))
    assert len(rows) == 32
    for truth, metric, unit, contrast, group, mean, tlo, thi, blo, bhi in rows:
        key = "margin_nats" if unit == "nats" else "effect_pp"

        def read(metric, group, pos, b, truth=truth, key=key):
            return float(index[truth, metric, group, pos, b][key])

        if group == "change_wish_minus_mention":
            field = "error_change" if metric == "error" else "naming_change"
            paired = [
                read(field, "wish", contrast, str(b))
                - read(field, "mention", contrast, str(b))
                for b in range(6)
            ]
        else:
            pos = contrast[-1]
            base = read("error", "base", "3", "mean") - read(
                "error", "base", pos, "mean"
            )
            paired = [
                read("error", "all", "3", str(b)) - read("error", "all", pos, str(b))
                for b in range(6)
            ]
            if group == "base":
                assert mean == pytest.approx(base)
                assert blo is None and bhi is None
                continue
            if group == "adapters_minus_base":
                paired = [x - base for x in paired]
        avg = fmean(paired)
        half = 2.570581835636305 * stdev(paired) / 6**0.5
        assert mean == pytest.approx(avg)
        assert (blo, bhi) == pytest.approx((avg - half, avg + half))
        assert tlo <= thi
