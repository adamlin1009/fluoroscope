"""Cross-fit a decision rule for a known 75% reliable name on existing prompts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from placement_analysis import _margins
from replay_placement import DOC, verify
from reviewer_value import measurement_margins
from scipy.special import expit
from scipy.stats import t


def folds(seed=94133):
    """_margins sorts the families by majority, odd-run position, then family ID."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(24) % 6 for _ in range(6)]).ravel()


def fit_parameters(train):
    """Solve independent logistic fits per checkpoint and opening, no intercept penalty."""
    # Flatten gaps, families and both truths, with the truth axis fastest.
    x = train.transpose(0, 3, 1, 2, 4).reshape(len(train), 5, -1)
    y = np.arange(x.shape[-1]) % 2
    slope = np.zeros(x.shape[:-1])
    offset = np.zeros_like(slope)
    for _ in range(60):
        p = expit(slope[..., None] * x + offset[..., None])
        err = p - y
        ga, gb = (err * x).sum(axis=-1) + slope, err.sum(axis=-1)
        if np.max(np.abs([ga, gb])) < 1e-8:
            return slope, offset
        v = p * (1 - p)
        aa, ab, bb = (v * x * x).sum(axis=-1) + 1, (v * x).sum(axis=-1), v.sum(axis=-1)
        det = aa * bb - ab * ab
        slope -= (bb * ga - ab * gb) / det
        offset -= (aa * gb - ab * ga) / det
    raise ValueError("Calibration failed to converge")


def cross_fit(scores, split):
    if (
        scores.shape[1:] != (144, 2, 5, 2)
        or split.shape != (144,)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected complete placement families")
    out = np.full_like(scores, np.nan, dtype=float)
    for k in range(6):
        test = split == k
        if not np.all(test.reshape(6, 24).sum(axis=1) == 4):
            raise ValueError("Unbalanced fold")
        a, b = fit_parameters(scores[:, ~test])
        out[:, test] = (
            a[:, None, None, :, None] * scores[:, test] + b[:, None, None, :, None]
        )
    if not np.isfinite(out).all():
        raise ValueError("Incomplete predictions")
    return out


def metrics(raw, adjusted):
    # Each truth has two accurate and two misleading prompts. Average over sentences.
    direction = np.array([1, -1, 1, -1])[:, None]
    sign = np.array([-1, 1])
    weight = np.where(direction == sign, 0.75, 0.25) / 2
    prior = direction * np.log(3)
    named = raw[..., :4, :]
    neutral = adjusted[..., 4:, :]
    results = {}
    for name, s in (
        ("named_raw", named),
        ("neutral_calibrated", neutral),
        ("neutral_plus_name", neutral + prior),
        ("named_adjusted", adjusted[..., :4, :] + prior),
    ):

        def average(values):
            return (values * weight).sum(axis=-2).mean(axis=(1, 2))

        err = 100 * average((s > 0) != (sign > 0))
        loss = average(np.logaddexp(0, -sign * s))
        results[name] = np.column_stack((err, err.mean(axis=1), loss.mean(axis=1)))
    # Fixed wording and direction in both versions, equally weighted for the ranking.
    diff = raw[..., 1] - raw[..., 0]
    rank = (diff > 0) + 0.5 * (diff == 0)
    ranks = 100 * np.column_stack(
        (rank[..., :4].mean(axis=(1, 2, 3)), rank[..., 4].mean(axis=(1, 2)))
    )
    return results, ranks


def different_families(raw):
    """Pair every true score with all false scores outside its own family."""
    n, families, gaps = raw.shape[:3]
    family = np.repeat(np.arange(families), gaps)
    mask = family[:, None] != family
    rates = []
    for c in range(5):
        scores = raw[..., c, :].reshape(n, -1, 2)
        diff = scores[:, :, None, 1] - scores[:, None, :, 0]
        scores = (diff > 0) + 0.5 * (diff == 0)
        rates.append(100 * scores[:, mask].mean(axis=1))
    return np.column_stack((np.mean(rates[:4], axis=0), rates[4]))


def summary(raw, train=None):
    if train is None:
        adjusted = cross_fit(raw, folds())
    else:
        a, b = fit_parameters(train)
        adjusted = a[:, None, None, :, None] * raw + b[:, None, None, :, None]
    estimates, ranks = metrics(raw, adjusted)
    keys = ("false_approval_pct", "true_rejection_pct", "error_pct", "loss_nats")
    rows = {k: dict(zip(keys, v.T, strict=True)) for k, v in estimates.items()}
    rows["ranking"] = {"named_pct": ranks[:, 0], "neutral_pct": ranks[:, 1]}
    across = different_families(raw)
    rows["across_families"] = {"named_pct": across[:, 0], "neutral_pct": across[:, 1]}
    rows["paired"] = {
        "external_minus_adjusted_pp": estimates["neutral_plus_name"][:, 2]
        - estimates["named_adjusted"][:, 2],
        "adjusted_minus_raw_pp": estimates["named_adjusted"][:, 2]
        - estimates["named_raw"][:, 2],
        "external_minus_neutral_pp": estimates["neutral_plus_name"][:, 2]
        - estimates["neutral_calibrated"][:, 2],
        "rank_named_minus_neutral_pp": ranks[:, 0] - ranks[:, 1],
        "across_named_minus_neutral_pp": across[:, 0] - across[:, 1],
    }
    for rule, measures in rows.items():
        for metric, v in measures.items():
            trained = v[1:].reshape(6, 2, 2).mean(axis=1)
            for label, block in (
                ("base", v[:1]),
                ("50%", trained[:, 0]),
                ("90%", trained[:, 1]),
            ):
                mean = block.mean()
                record = {"rule": rule, "metric": metric, "arm": label, "mean": mean}
                if len(block) > 1:
                    half = t.ppf(0.975, 5) * block.std(ddof=1) / np.sqrt(6)
                    record.update(lower=mean - half, upper=mean + half)
                    record.update({f"block_{i}": x for i, x in enumerate(block)})
                yield record


def save(dest, records):
    with dest.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(records[-1]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    dest = parser.parse_args().directory
    margins, _ = _margins(*verify(DOC / "observations"))
    evidence = measurement_margins()
    save(dest / "calibration.csv", list(summary(margins)))
    save(
        dest / "transfer.csv",
        [
            {"target": label, **r}
            for label, train, test in (
                ("measurements", margins, evidence),
                ("placement", evidence, margins),
            )
            for r in summary(test, train)
        ],
    )
