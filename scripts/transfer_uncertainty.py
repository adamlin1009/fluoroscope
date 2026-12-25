"""Refit both decision rules while resampling calibration, target and training blocks."""

import argparse
import csv
from pathlib import Path

import numpy as np
from placement_analysis import _margins
from placement_calibration import fit_parameters
from replay_placement import DOC, verify
from reviewer_value import measurement_margins
from risk_curve import CASES

TRIPLICATE = (35, 46, 93)
DRAWS = 4000
SEED = 94134


def resample(rng):
    blocks = rng.integers(6, size=6)
    # Rows 35, 46 and 93 have the same displayed numbers up to row order.
    cluster = rng.integers(103, size=103)
    members = np.arange(105)
    members[list(TRIPLICATE)] = 35
    _, labels = np.unique(members, return_inverse=True)
    measurements = np.repeat(
        np.arange(105), np.bincount(cluster, minlength=103)[labels]
    )
    placement = (24 * np.arange(6)[:, None] + rng.integers(24, size=(6, 24))).ravel()
    return blocks, measurements, placement


def contrast(train, test):
    """Accuracy, shown minus separate, in points per fit. Avoid unnecessary loss fits."""
    slope, offset = fit_parameters(train)
    pred = slope[:, None, None, :, None] * test + offset[:, None, None, :, None]
    direction = np.array([1, -1, 1, -1])[:, None]
    prior = direction * np.log(3)
    correct = direction == np.array([-1, 1])
    truth = np.array([False, True])
    shown = (pred[..., :4, :] + prior > 0) == truth
    separate = (pred[..., 4:, :] + prior > 0) == truth
    return (np.where(correct, 1.5, 0.5) * (shown.astype(int) - separate)).mean(
        axis=(1, 2, 3, 4)
    ) * 100


def paired(placement, measurements, blocks):
    chosen, index = np.unique(blocks, return_inverse=True)
    fits = (chosen[:, None] * 4 + np.arange(4)).ravel()
    p, m = placement[fits], measurements[fits]
    values = np.stack([contrast(p, m), contrast(m, p)])
    # Rows are measurements then placement. Columns are 50% then 90% training.
    return values.reshape(2, len(chosen), 2, 2)[:, index].mean(axis=(1, 2))


def rank_tables(scores):
    """Changes in ranking credit for each block, arm and choice of cases."""

    def change(delta):
        credit = (delta > 0) + 0.5 * (delta == 0)
        diff = credit[..., :4].mean(axis=-1) - credit[..., 4]
        return 100 * diff.reshape(6, 2, 2, *diff.shape[1:]).mean(axis=1)

    positive, negative = scores[..., 1], scores[..., 0]
    within = change(positive - negative).mean(axis=-1)
    across = np.zeros((*within.shape, within.shape[-1]))
    for i in range(scores.shape[2]):
        for j in range(scores.shape[2]):
            across += change(positive[:, :, None, i, :] - negative[:, None, :, j, :])
    return within, across / scores.shape[2] ** 2


def weighted_ranks(tables, blocks, cases):
    within, across = tables
    weights = np.bincount(cases, minlength=within.shape[-1]).astype(float)
    pairs = np.outer(weights, weights)
    np.fill_diagonal(pairs, 0)
    a = np.einsum("bai,i->ba", within, weights) / weights.sum()
    b = np.einsum("baij,ij->ba", across, pairs) / pairs.sum()
    return np.stack([a[blocks].mean(axis=0), b[blocks].mean(axis=0)])


def draws(placement, measurements, draws=DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    estimates = np.empty((draws, 3, 2, 2))
    mt, pt = rank_tables(measurements), rank_tables(placement)
    for i in range(draws):
        blocks, m, p = resample(rng)
        estimates[i, 0] = paired(placement[:, p], measurements[:, m], blocks)
        estimates[i, 1:, 0] = weighted_ranks(mt, blocks, m)
        estimates[i, 1:, 1] = weighted_ranks(pt, blocks, p)
    return estimates


def summarize(placement, measurements, n=DRAWS):
    blocks = np.arange(6)
    ranks = np.stack(
        [
            weighted_ranks(rank_tables(a), blocks, np.arange(a.shape[1]))
            for a in (measurements, placement)
        ],
        axis=1,
    )
    ref = np.concatenate([paired(placement, measurements, blocks)[None], ranks])
    samples = draws(placement, measurements, n)
    lower, upper = np.quantile(samples, [0.025, 0.975], axis=0)
    for k, metric in enumerate(
        (
            "external_minus_adjusted_pp",
            "rank_named_minus_neutral_pp",
            "across_named_minus_neutral_pp",
        )
    ):
        for i, target in enumerate(("measurements", "placement")):
            for j, arm in enumerate(("50%", "90%")):
                yield {
                    "metric": metric,
                    "target": target,
                    "arm": arm,
                    "mean": ref[k, i, j],
                    "lower": lower[k, i, j],
                    "upper": upper[k, i, j],
                    "draws": n,
                    "seed": SEED,
                }


def inputs():
    if list(CASES) != [f"evidence-v1-{k:04d}" for k in range(105)]:
        raise ValueError("Measurement display clusters require original case order")
    margins, _ = _margins(*verify(DOC / "observations"))
    return margins[1:], measurement_margins()[1:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    dest = parser.parse_args().path
    rows = list(summarize(*inputs()))
    with dest.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
