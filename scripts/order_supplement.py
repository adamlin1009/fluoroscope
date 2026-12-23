"""Exploratory contrasts selected after observing the position profile."""

import csv
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev

import numpy as np
from order_analysis import ARMS, FITS


def summarize(values, draws):
    table = values.mean(axis=0)
    dist = np.sort(table[draws].mean(axis=1))
    avg = fmean(table)
    lo = hi = None
    if len(values) > 1:
        half = 2.570581835636305 * stdev(values.mean(axis=1)) / sqrt(6)
        lo, hi = avg - half, avg + half
    return avg, dist[50], dist[1949], lo, hi


def estimates(records):
    lookup = {(r["truth"], r["case"], r["fit"], int(r["position"])): r for r in records}
    if (
        len(records) != len(lookup)
        or len(lookup) != 103 * 25 * 3
        or any(int(r["decisions"]) != 8 for r in records)
    ):
        raise ValueError("Unexpected cell coverage")
    rng = Random(117)
    for truth, n in (("NO", 54), ("YES", 49)):
        cases = sorted({r["case"] for r in records if r["truth"] == truth})
        if len(cases) != n:
            raise ValueError("Incorrect table count")
        draws = np.array(
            [[int(rng.random() * n) for _ in range(n)] for _ in range(2000)]
        )
        for metric, field, unit, scale in (
            ("error", "errors", "pp", 100 / 8),
            ("error", "error_nats", "nats", 1),
            ("naming", "gap_votes", "pp", 100 / 4),
            ("naming", "gap_nats", "nats", 1),
        ):
            values = scale * np.array(
                [
                    [
                        [float(lookup[truth, c, f, k][field]) for k in (1, 2, 3)]
                        for c in cases
                    ]
                    for f in FITS
                ]
            )
            cells = values[1:].reshape(6, 4, n, 3)
            if metric == "error":
                for earlier in (1, 2):
                    base = values[:1, :, 2] - values[:1, :, earlier - 1]
                    blocks = (cells[:, :, :, 2] - cells[:, :, :, earlier - 1]).mean(
                        axis=1
                    )
                    for model, v in (
                        ("base", base),
                        ("adapters", blocks),
                        ("adapters_minus_base", blocks - base),
                    ):
                        yield (
                            truth,
                            metric,
                            unit,
                            f"3-{earlier}",
                            model,
                            *summarize(v, draws),
                        )
            shifts = cells[:, :, :, 2] - cells[:, :, :, :2].mean(axis=3)
            by_arm = dict(zip(ARMS, shifts.transpose(1, 0, 2), strict=True))
            wish = by_arm["wish-skewed"] - by_arm["wish-balanced"]
            mention = by_arm["mention-skewed"] - by_arm["mention-balanced"]
            yield (
                truth,
                metric,
                unit,
                "last_minus_early",
                "change_wish_minus_mention",
                *summarize(wish - mention, draws),
            )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tables", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    with args.tables.open() as src:
        results = list(estimates(list(csv.DictReader(src))))
    with args.out.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "truth",
                "metric",
                "unit",
                "contrast",
                "group",
                "mean",
                "table_lower",
                "table_upper",
                "block_lower",
                "block_upper",
            ]
        )
        w.writerows(results)
