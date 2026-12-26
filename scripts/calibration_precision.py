"""Estimate paired precision using only the previously released development scores."""

import argparse
import csv
from pathlib import Path

import numpy as np
from placement_calibration import fit_parameters, folds
from transfer_uncertainty import inputs, resample

SIZES = (72, 96, 120, 144, 192, 240, 288, 384)
SEED = 95001
N = 1200


def benefit(raw, ab):
    """External accuracy minus shown accuracy by fit and pseudo-target family."""
    a, b = ab
    calibrated = a[:, None, None, :, None] * raw + b[:, None, None, :, None]
    sign = np.array([1, -1, 1, -1])[:, None]
    truth = np.array([False, True])
    prior = sign * np.log(3)
    ext = (calibrated[..., 4:, :] + prior > 0) == truth
    shown = (calibrated[..., :4, :] + prior > 0) == truth
    return 100 * (
        (ext.astype(int) - shown) * np.where((sign > 0) == truth, 1.5, 0.5)
    ).mean(axis=(2, 3, 4))


def estimate(placement, measurements, draws=N):
    split = folds()
    rng = np.random.default_rng(SEED)
    draws_by_size = {k: [] for k in (*SIZES, 0)}
    for _ in range(draws):
        blocks, m, p = resample(rng)
        # Preserve common draws over folds and fit blocks. No target scores in its
        # own calibration. The initial resampling creates a variable fit count.
        fits = (np.unique(blocks)[:, None] * 4 + np.arange(4)).ravel()
        weight = np.bincount(blocks, minlength=6)[fits // 4] / 24
        scores = placement[fits]
        effect = benefit(scores, fit_parameters(measurements[fits][:, m]))
        for k in range(6):
            train = p[split[p] != k]
            test = split == k
            effect[:, test] -= benefit(
                scores[:, test], fit_parameters(scores[:, train])
            )
        proxy = (weight @ effect).reshape(6, 24)
        draws_by_size[0].append(proxy.mean())
        for n in SIZES:
            idx = rng.integers(24, size=(6, n // 6))
            draws_by_size[n].append(np.take_along_axis(proxy, idx, axis=1).mean())
    for size, values in draws_by_size.items():
        lo, hi = np.quantile(values, [0.025, 0.975])
        spread = np.std(values, ddof=1)
        yield {
            "families": size or "target_fixed",
            "half_span_pp": (hi - lo) / 2,
            "sd_pp": spread,
            "approx_80pct_signal_pp": 2.8 * spread,
            "draws": draws,
            "seed": SEED,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    dest = parser.parse_args().output
    rows = list(estimate(*inputs()))
    with dest.open("x", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
