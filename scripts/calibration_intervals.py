"""Paired source contrasts and resampling of blocks, calibration and target cases."""

import numpy as np
from calibration_analysis import advantage, apply_source, fit_parameters, save
from scipy.stats import t
from transfer_uncertainty import resample

DRAWS = 4000
SEED = 95004
LABELS = (
    "overall",
    "majority_wrong",
    "majority_right",
    "gap1",
    "gap9",
    "original",
    "paraphrase",
    "wish",
    "mention",
    "train50",
    "train90",
    "majority_right_minus_wrong",
    "gap1_minus_gap9",
    "paraphrase_minus_original",
    "train90_minus_train50",
)
CONTRASTS = ("A_measurements", "A_synthetic", "C")


def target_sample(rng):
    return (5 * np.arange(48)[:, None] + rng.integers(5, size=(48, 5))).ravel()


def summarize(data):
    """Effects by block, with each target group and training reliability equally weighted."""
    # Reshaped axes are block, training frame, training reliability, target
    # speech act, family, majority, gap and wording.
    v = data.reshape(-1, 2, 2, 2, 120, 2, 2, 2).mean(axis=(1, 4))

    def pair(k):
        return v.mean(axis=tuple(j for j in range(1, 6) if j != k)).T

    t0, t1 = pair(1)
    s0, s1 = pair(2)
    a, b = pair(3)
    c, d = pair(4)
    e, f = pair(5)
    return np.column_stack(
        [(a + b) / 2, a, b, c, d, e, f, s0, s1, t0, t1, b - a, c - d, f - e, t1 - t0]
    )


def table(effects):
    m, p = map(summarize, effects)
    return np.stack([m, p, m - p], axis=1)


def bootstrap(raw, panels, effects, n=DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    joint = np.empty((n, 3, len(LABELS)))
    fixed = np.empty_like(joint)
    for j in range(n):
        blocks, m, p = resample(rng)
        families = target_sample(rng)
        chosen, inverse = np.unique(blocks, return_inverse=True)
        fits = 1 + (chosen[:, None] * 4 + np.arange(4)).ravel()
        new = raw[fits][:, families]
        refitted = []
        frozen = []
        for prior, case, calibrated in zip(panels, (m, p), effects, strict=True):
            weights = fit_parameters(prior[fits][:, case])
            refitted.append(advantage(apply_source(new, weights)))
            frozen.append(calibrated[fits][:, families])
        joint[j] = table(refitted)[inverse].mean(axis=0)
        fixed[j] = table(frozen)[inverse].mean(axis=0)
    return joint, fixed


def records(effects, draws):
    blocks = table([s[1:] for s in effects])
    estimates = blocks.mean(axis=0)
    half = t.ppf(0.975, 5) * blocks.std(axis=0, ddof=1) / np.sqrt(6)
    bounds = [np.quantile(d, [0.025, 0.975], axis=0) for d in draws]
    for i in (2, 0, 1):
        for j, label in enumerate(LABELS):
            avg = estimates[i, j]
            yield {
                "contrast": CONTRASTS[i],
                "group": label,
                "mean_pp": avg,
                "joint_lower": bounds[0][0, i, j],
                "joint_upper": bounds[0][1, i, j],
                "fixed_lower": bounds[1][0, i, j],
                "fixed_upper": bounds[1][1, i, j],
                "block_lower": avg - half[i, j],
                "block_upper": avg + half[i, j],
                **{f"block_{k}": v for k, v in enumerate(blocks[:, i, j])},
            }


def report(out, raw, panels, effects, n=DRAWS):
    results = list(records(effects, bootstrap(raw, panels, effects, n=n)))
    save(out / "contrasts.csv", results)
    return results[0]
