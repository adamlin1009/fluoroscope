"""Cross-fit the two gap conditions on the same Qwen families and score both."""

import argparse
from itertools import product
from pathlib import Path

import calibration_analysis as study
import numpy as np
from calibration_composition import splits
from calibration_intervals import target_sample
from calibration_review import GROUPS, REPS, data
from placement_calibration import fit_parameters

GAP_SEED = 97702


def conversions(raw, sample):
    """Yield one prediction per test instance in the resampled population.

    Pool both majority variants within training, indexed separately by gap.
    The fitted margins are ordered by training gap, model, test case and
    then the original majority, gap, opening and truth axes.
    """
    m = len(raw)
    for tr, te, _ in splits(sample):
        learn = raw[:, tr].transpose(3, 0, 1, 2, 4, 5).reshape(2 * m, len(tr), 2, 5, 2)
        a, b = (x.reshape(2, m, 1, 1, 1, 5, 1) for x in fit_parameters(learn))
        yield te, a * raw[None, :, te] + b


def gap_advantage(raw, sample):
    total = np.zeros((2, len(raw)))
    seen = 0
    for indices, z in conversions(raw, sample):
        total += study.advantage(z).mean(axis=(3, 4, 5)).sum(axis=2)
        seen += len(indices)
    if seen != len(sample):
        raise ValueError("Test instances were lost")
    return total / seen


def oof(raw):
    """For diagnostic cells only, fit one conversion per gap and majority state."""
    ids = np.arange(240)
    ordered = np.full((2, *raw.shape), np.nan)
    for te, z in conversions(raw, ids):
        ordered[:, :, te] = z
    matched = np.empty_like(raw)
    special = np.full_like(raw, np.nan)
    for g in range(2):
        matched[:, :, :, g] = ordered[g, :, :, :, g]
    for tr, te, _ in splits(ids):
        reference = raw[:, tr]
        for maj, g in product(range(2), repeat=2):
            train = reference[:, :, maj, g : g + 1]
            a, b = (x[:, None, :, None] for x in fit_parameters(train))
            special[:, te, maj, g] = raw[:, te, maj, g] * a + b
    if not all(np.isfinite(x).all() for x in (ordered, matched, special)):
        raise ValueError("Incomplete predictions")
    return {
        "gap1": ordered[0],
        "gap9": ordered[1],
        "match_gap": matched,
        "match_gap_and_majority": special,
    }


def estimates(values, blocks):
    """Two populations. Each column contains both gap effects and their difference."""
    if values.shape != (2, 25):
        raise ValueError("Expected 24 adapters and base in each gap")
    adapter = values[:, 1:].reshape(2, 6, 4)[:, blocks].mean(axis=(1, 2))
    groups = np.stack([adapter, values[:, 0]], axis=1)
    return np.vstack([groups, groups[1] - groups[0]])


def bootstrap(raw, reps):
    rng = np.random.default_rng(GAP_SEED)
    draws = []
    for i in range(reps):
        blocks = rng.integers(0, 6, 6)
        idx = target_sample(rng)
        values = gap_advantage(raw, idx)
        draws.append(estimates(values, blocks))
        if (i + 1) % 100 == 0:
            print("Gap resamples", i + 1, flush=True)
    return np.stack(draws)


GAPS = ("gap1", "gap9", "gap9_minus_gap1")


def summaries(raw, draws):
    values = estimates(gap_advantage(raw, np.arange(240)), np.arange(6))
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    for i, label in enumerate(GAPS):
        for j, group in enumerate(GROUPS):
            yield {
                "group": group,
                "condition": label,
                "A_pp": values[i, j],
                "low": low[i, j],
                "high": high[i, j],
                "seed": GAP_SEED,
                "draws": len(draws),
            }


def each_draw(draws):
    for i, x in enumerate(draws):
        yield {
            "replicate": i,
            **{
                group + "_" + label: x[k, j]
                for j, group in enumerate(GROUPS)
                for k, label in enumerate(GAPS)
            },
        }


def cell_values(predictions):
    for label, z in predictions.items():
        metrics = {}
        for rule, x in (("separate", z[..., 4:, :]), ("shown", z[..., :4, :])):
            odds = x + study.PRIOR
            for key, value in (
                ("acc_pct", 100 * ((odds > 0) == (study.TRUTH > 0))),
                ("loss_nats", np.logaddexp(0, -odds * study.TRUTH)),
            ):
                a = (value * study.WEIGHTS).reshape(len(x), 240, 2, 2, 2, 2, 2)
                metrics[rule + "_" + key] = a.mean(axis=(1, -1, -2))
        a = metrics["separate_acc_pct"] - metrics["shown_acc_pct"]
        np.testing.assert_allclose(a, study.advantage(z).mean(axis=1), atol=1e-10)
        for group, sel in GROUPS.items():
            for majority, g, w in product(range(2), repeat=3):
                idx = (sel, majority, g, w)
                yield {
                    "group": group,
                    "source": label,
                    "majority_correct": majority,
                    "gap": 1 + 8 * g,
                    "wording": ["original", "paraphrase"][w],
                    **{k: v[idx].mean() for k, v in metrics.items()},
                    "A_pp": a[idx].mean(),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    dest = parser.parse_args().out
    dest.mkdir(parents=True)
    raw, _, historical = data()
    pred = dict(zip(study.SOURCES, historical, strict=True))
    pred.update(oof(raw))
    study.save(dest / "cells.csv", cell_values(pred))
    draws = bootstrap(raw, REPS)
    study.save(dest / "draws.csv", each_draw(draws))
    study.save(dest / "gap.csv", summaries(raw, draws))


if __name__ == "__main__":
    main()
