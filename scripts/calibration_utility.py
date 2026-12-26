"""Exploratory absolute utility of the two procedures against following the hint."""

import argparse
import csv
from pathlib import Path

import calibration_analysis as analysis
import calibration_composition as composition
import calibration_intervals as intervals
import numpy as np
from calibration_analysis import DIRECTION, PRIOR, SOURCES, TRUTH, WEIGHTS, save
from calibration_sensitivity import CELLS
from scipy.stats import binom
from transfer_uncertainty import resample

SEED = 95006
DRAWS = 1000
LOCAL = ("mixed", "aligned", "opposed")
RULES = ("separate", "shown")
HINT_LOSS = -(0.75 * np.log(0.75) + 0.25 * np.log(0.25))


def votes(z, detail):
    """Average the joint distribution over truth and hint within each display."""
    # z has axes model, family, majority, gap, opening and truth.
    if (np.abs(z[..., 4, :]) == np.log(3)).any():
        raise ValueError("Exact boundary needs asymmetric tie accounting")
    rules = []
    for k, odds in enumerate([z[..., 4:, :] + PRIOR, z[..., :4, :] + PRIOR]):
        disagree = (odds > 0) != (DIRECTION > 0)
        right = TRUTH == DIRECTION
        recovered = 25 * disagree[..., ~right].mean(axis=-1)
        harm = 75 * disagree[..., right].mean(axis=-1)
        loss = (np.logaddexp(0, -odds * TRUTH) * WEIGHTS).mean(axis=(-2, -1))
        values = [recovered - harm]
        if detail:
            high = np.abs(z[..., 4, :]) > np.log(3)
            success = (z[..., 4, :] > 0) == (TRUTH > 0)
            values += [
                recovered,
                harm,
                loss,
                100 * high.mean(axis=-1),
                100 * (high & success).mean(axis=-1),
            ]
            if k == 0 and not np.allclose(values[0], values[5] - 0.75 * values[4]):
                raise ValueError("Threshold identity failed")
        else:
            values.append(HINT_LOSS - loss)
        rules.append(np.stack(values, axis=-1))
    return np.stack(rules, axis=-2)


def local(raw, sample, detail):
    """Train only on out-of-fold siblings. Average votes for the two mixed fits."""
    result = np.zeros((3, len(raw), 2, 2, 2, 6 if detail else 2))
    for train, test, flags in composition.splits(sample):
        modes = [(0, flags, 0.5), (0, 1 - flags, 0.5)]
        modes += [(1, 1, 1), (2, 0, 1)]
        for idx, sibling, weight in modes:
            a, b = analysis.fit_parameters(raw[:, train, sibling])
            z = (
                raw[:, test] * a[:, None, None, None, :, None]
                + b[:, None, None, None, :, None]
            )
            result[idx] += weight * votes(z, detail).sum(axis=1)
    return result / len(sample)


def transferred(raw, data, detail):
    z = analysis.apply_source(raw, analysis.fit_parameters(data))
    return votes(z, detail).mean(axis=1)


def describe(raw, panels):
    a = raw[1:]
    frozen = [transferred(a, p[1:], True) for p in panels]
    values = [*frozen, *local(a, np.arange(240), True)]
    for label, results in zip((*SOURCES, *LOCAL), values, strict=True):
        table = results.mean(axis=0).reshape(4, 2, 6)
        for cell, counts in zip(
            ("all", *CELLS), [table.mean(axis=0), *table], strict=True
        ):
            for rule, metrics in zip(RULES, counts, strict=True):
                gain, correct, harm, loss, high, hit = metrics
                yield {
                    "source": label,
                    "cases": cell,
                    "rule": rule,
                    "accuracy_pct": 75 + gain,
                    "gain_over_hint_pp": gain,
                    "wrong_corrected_per_100": correct,
                    "right_overruled_per_100": harm,
                    "log_loss_nats": loss,
                    "neutral_high_pct": high if rule == "separate" else "",
                    "high_accuracy_pct": 100 * hit / high
                    if rule == "separate" and high
                    else "",
                }


def bootstrap(raw, panels, n=DRAWS):
    rng = np.random.default_rng(SEED)
    result = []
    for _ in range(n):
        blocks, m, p = resample(rng)
        sample = intervals.target_sample(rng)
        chosen, index = np.unique(blocks, return_inverse=True)
        fits = 1 + (chosen[:, None] * 4 + np.arange(4)).ravel()
        selected = raw[fits]
        prior = [
            transferred(selected[:, sample], data[fits][:, ids], False)
            for data, ids in zip(panels, (m, p), strict=True)
        ]
        estimates = np.stack([*prior, *local(selected, sample, False)])
        by_fit = estimates.mean(axis=(2, 3))
        by_block = by_fit.reshape(5, len(chosen), 4, 2, 2).mean(axis=2)
        result.append(by_block[:, index].mean(axis=1))
    return np.array(result)


def uncertainty(records, draws, *, loss=False):
    point = np.array(
        [
            [
                next(
                    HINT_LOSS - v["log_loss_nats"] if loss else v["gain_over_hint_pp"]
                    for v in records
                    if v["source"] == src and v["rule"] == rule and v["cases"] == "all"
                )
                for rule in RULES
            ]
            for src in (*SOURCES, *LOCAL)
        ]
    )

    def extend(x):
        return np.concatenate([x, x[..., 2:3, :] - x[..., [0, 1, 3, 4], :]], axis=-2)

    lower, upper = np.quantile(extend(draws[..., int(loss)]), [0.025, 0.975], axis=0)
    for i, contrast in enumerate(
        (
            "measurements_minus_hint",
            "synthetic_minus_hint",
            "mixed_minus_hint",
            "aligned_minus_hint",
            "opposed_minus_hint",
            "mixed_minus_measurements",
            "mixed_minus_synthetic",
            "mixed_minus_aligned",
            "mixed_minus_opposed",
        )
    ):
        for j, rule in enumerate(RULES):
            yield {
                "contrast": contrast,
                "rule": rule,
                ("nats_saved" if loss else "mean_pp"): extend(point)[i, j],
                "lower": lower[i, j],
                "upper": upper[i, j],
                "draws": len(draws),
                "seed": SEED,
            }


def endpoint_precision(joint):
    """Central 95% order statistic bands for Monte Carlo error, conditional on the data."""
    draws = np.sort(
        joint[:, intervals.CONTRASTS.index("C"), intervals.LABELS.index("overall")]
    )
    n = len(draws)
    for p in (0.025, 0.975):
        lo, hi = map(int, binom.interval(0.95, n, p))
        if not 1 <= lo <= hi < n:
            raise ValueError("Insufficient draws for endpoint bands")
        # If K of n draws lie below the population quantile, it lies between
        # the Kth and (K+1)th order stats, using 1-based ranks.
        yield {
            "percentile": 100 * p,
            "estimate": np.quantile(draws, p),
            "mc_lower": draws[lo - 1],
            "mc_upper": draws[hi],
            "rank_lower": lo,
            "rank_upper": hi + 1,
            "draws": n,
            "seed": intervals.SEED,
        }


def check(out, records):
    def read(name):
        with (out / name).open() as f:
            return list(csv.DictReader(f))

    ref = {(r["source"], r["rule"]): r for r in read("overrides.csv")}
    scores = {}
    for r in records:
        if r["cases"] != "all":
            continue
        key = r["source"], r["rule"]
        scores[key] = r["accuracy_pct"]
        if key in ref and not np.isclose(
            scores[key], float(ref[key]["accuracy_pct"]), rtol=0, atol=1e-10
        ):
            raise ValueError("Historical procedure changed")
    for r in read("composition.csv"):
        name = r["calibration"]
        if r["model"] == "adapters" and name in LOCAL:
            diff = scores[name, "separate"] - scores[name, "shown"]
            if not np.isclose(diff, float(r["mean_pp"]), rtol=0, atol=1e-10):
                raise ValueError("Out-of-fold procedure changed")


def report(out, raw, panels):
    rows = list(describe(raw, panels))
    check(out, rows)
    save(out / "utility.csv", rows)
    print("Verified absolute scores and threshold decomposition", flush=True)
    draws = bootstrap(raw, panels)
    save(out / "utility_intervals.csv", uncertainty(rows, draws))
    save(out / "loss_intervals.csv", uncertainty(rows, draws, loss=True))


if __name__ == "__main__":
    import replay_calibration as replay

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prompts, records, _ = replay.verify_files(replay.PUBLIC)
    raw = analysis.margins(prompts, records)
    panels = analysis.sources()
    report(args.out, raw, panels)
