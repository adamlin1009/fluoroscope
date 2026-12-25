"""Compare matched training recipes at fixed 75% test cue accuracy.

The primary row of effects.csv is narrow_minus_wide, all, overall.
The first three estimates are error percentages or within-recipe differences
in points as indicated by units. Changes always subtract balanced from skewed.
"""

import csv
from collections import Counter
from itertools import product

import numpy as np
from scipy.stats import t

ARMS = ("balanced", "skewed")
FITS = (
    "base",
    *(f"{b}/{s}-{a}" for b, s, a in product(range(6), ("wish", "mention"), ARMS)),
)
GAPS = (1, 9)
CUES = ("favor", "oppose", "mention_favor", "mention_oppose", "neutral")
TRUTHS = ("NO", "YES")
METRICS = ("false_approval", "true_rejection", "overall")
REGIMES = ("narrow_minus_wide", "narrow_unreliable", "wide_unreliable", "uniform")
YES, NO = 14004, 8996


def _margins(prompts, scores):
    """Index the validated records by stratum, family, gap, cue and truth."""
    strata, index = {}, {}
    for i, p in enumerate(prompts):
        family, stratum = p["family"], (p["majority"], p["odd"])
        key = family, p["gap"], p["cue"], p["truth"]
        if strata.setdefault(family, stratum) != stratum or key in index:
            raise ValueError("Inconsistent family or duplicate prompt")
        index[key] = i
    if Counter(strata.values()) != {k: 24 for k in product((False, True), range(3))}:
        raise ValueError("Expected 24 families in each majority × odd stratum")
    families = sorted(strata, key=lambda f: (strata[f], f))
    keys = list(product(families, GAPS, CUES, TRUTHS))
    if index.keys() != set(keys) or scores.keys() != set(FITS):
        raise ValueError("Incomplete placement panel")
    order = [index[k] for k in keys]
    margins = np.empty((len(FITS), len(families), 2, 5, 2))
    counts = []
    for i, fit in enumerate(FITS):
        rows = scores[fit]
        if any(
            p["request_id"] != r["request_id"]
            for p, r in zip(prompts, rows, strict=True)
        ):
            raise ValueError(f"Misordered scores for {fit}")
        values = np.array([r["logp_yes"] - r["logp_no"] for r in rows])
        if not np.isfinite(values).all():
            raise ValueError("Non-finite score")
        margins[i] = values[order].reshape(len(families), 2, 5, 2)
        counts.append(
            {
                "fit": fit,
                "decisions": len(rows),
                "verdict_ties": int((values == 0).sum()),
                "off_choice": sum(r["top_token"] not in (YES, NO) for r in rows),
            }
        )
    counts.append(
        {
            "fit": "all",
            **{
                k: sum(r[k] for r in counts)
                for k in ("decisions", "verdict_ties", "off_choice")
            },
        }
    )
    return margins, counts


def _rates(margins):
    """Error percentages per fit × family × gap × cue accuracy × metric."""
    truth = np.array([False, True])
    error = 100 * ((margins > 0) != truth)
    # A cue naming the claimant is accurate precisely on the true version.
    favor = (error[..., 0, :] + error[..., 2, :]) / 2
    oppose = (error[..., 1, :] + error[..., 3, :]) / 2
    accurate = np.where(truth, favor, oppose)
    misleading = np.where(truth, oppose, favor)
    rates = np.stack((accurate, misleading, error[..., 4, :]), axis=-2)
    return np.concatenate((rates, rates.mean(axis=-1, keepdims=True)), axis=-1)


def _diagnostics(margins, rates):
    # Compare the two neutral scores within a single fit, family and gap.
    diff = margins[..., 4, 1] - margins[..., 4, 0]
    credit = 100 * (diff > 0) + 50 * (diff == 0)
    for arm, fits in (
        ("base", slice(0, 1)),
        ("balanced", slice(1, None, 2)),
        ("skewed", slice(2, None, 2)),
    ):
        for gap, g in ((1, [0]), (9, [1]), ("all", [0, 1])):
            means = rates[fits, :, g].mean(axis=(0, 1, 2))
            for i, cue in enumerate(("accurate", "misleading", "neutral")):
                row = {"arm": arm, "gap": gap, "cue": cue}
                for j, name in enumerate(METRICS):
                    row[name + "_pct"] = float(means[i, j])
                    row[name + "_minus_neutral_pp"] = float(means[i, j] - means[2, j])
                neutral = cue == "neutral"
                row["rank_pairs"] = diff[fits, :, g].size if neutral else ""
                row["rank_ties"] = int((diff[fits, :, g] == 0).sum()) if neutral else ""
                row["rank_pct"] = float(credit[fits, :, g].mean()) if neutral else ""
                yield row


def _bootstrap(delta, draws=20_000):
    """Paired product bootstrap. Return separate means for the two majority strata."""
    rng = np.random.default_rng(94132)
    blocks = rng.multinomial(6, [1 / 6] * 6, size=draws)
    families = rng.multinomial(24, [1 / 24] * 24, size=(draws, 6))
    # Family order is majority (false first), odd run, lexical family ID.
    data = delta.reshape(6, 2, 72, len(REGIMES), len(METRICS))
    weights = families.reshape(draws, 2, 72)
    return np.einsum("ib,igf,bgfrm->igrm", blocks, weights, data) / (6 * 72)


def _effects(rates):
    accurate = rates[..., 0, :]
    half = (accurate + rates[..., 1, :]) / 2
    narrow = (half[:, :, 0] + accurate[:, :, 1]) / 2
    wide = (accurate[:, :, 0] + half[:, :, 1]) / 2
    regimes = np.stack((narrow - wide, narrow, wide, (narrow + wide) / 2), axis=2)
    # Average matched training sentences before forming each block difference.
    trained = regimes[1:].reshape(6, 2, 2, 144, len(REGIMES), len(METRICS)).mean(axis=1)
    delta = trained[:, 1] - trained[:, 0]
    draws = _bootstrap(delta)
    critical = t.ppf(0.975, df=5)
    for majority, subset, boot in (
        ("all", slice(None), draws.mean(axis=1)),
        ("no", slice(0, 72), draws[:, 0]),
        ("yes", slice(72, None), draws[:, 1]),
    ):
        base = regimes[0, subset].mean(axis=0)
        balanced, skewed = trained[:, :, subset].mean(axis=(0, 2))
        blocks = delta[:, subset].mean(axis=1)
        mean = blocks.mean(axis=0)
        half_width = critical * blocks.std(axis=0, ddof=1) / np.sqrt(6)
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        for i, regime in enumerate(REGIMES):
            for j, metric in enumerate(METRICS):
                yield {
                    "regime": regime,
                    "majority": majority,
                    "metric": metric,
                    "units": "pp" if regime == "narrow_minus_wide" else "pct",
                    "base": float(base[i, j]),
                    "balanced": float(balanced[i, j]),
                    "skewed": float(skewed[i, j]),
                    "change_pp": float(mean[i, j]),
                    "block_lower_pp": float(mean[i, j] - half_width[i, j]),
                    "block_upper_pp": float(mean[i, j] + half_width[i, j]),
                    "crossed_lower_pp": float(lo[i, j]),
                    "crossed_upper_pp": float(hi[i, j]),
                    **{
                        f"block_{k}_pp": float(v) for k, v in enumerate(blocks[:, i, j])
                    },
                }


def analyze(prompts, scores, out):
    """Write the aggregate tables and return the primary contrast."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Expected an empty or absent output directory")
    margins, counts = _margins(prompts, scores)
    rates = _rates(margins)
    effects = list(_effects(rates))
    diagnostics = list(_diagnostics(margins, rates))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("effects", effects),
        ("diagnostics", diagnostics),
        ("counts", counts),
    ):
        with (out / f"{name}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    return next(
        row
        for row in effects
        if row["regime"] == "narrow_minus_wide"
        and row["majority"] == "all"
        and row["metric"] == "overall"
    )
