"""Change which majority sibling supplies calibration with paired out-of-fold scores."""

import numpy as np
from calibration_analysis import advantage, fit_parameters, save
from calibration_intervals import target_sample

N = 1000
SEED = 95005


def splits(sample):
    # Sorted by frame and then 24 strata of five families per frame.
    for frame in range(2):
        ids = sample[sample // 120 == frame]
        for k in range(5):
            test = ids[ids % 5 == k]
            train = ids[ids % 5 != k]
            if not len(test):
                continue
            if not len(train):
                raise ValueError("Empty calibration fold")
            yield train, test, ((train - k) % 5 % 2).astype(int)


def paired(raw, sample):
    """One calibration sibling per training family. All observations stay in their fold."""
    total = np.zeros((4, len(raw)))
    for train, test, use_aligned in splits(sample):
        target = raw[:, test]
        # Four conditions. The two complementary mixtures have equal size.
        for i, flag in enumerate((1, use_aligned, 1 - use_aligned, 0)):
            fit = raw[:, train, flag]
            a, b = fit_parameters(fit)
            adjusted = (
                target * a[:, None, None, None, :, None]
                + b[:, None, None, None, :, None]
            )
            total[i] += advantage(adjusted).mean(axis=(2, 3, 4)).sum(axis=1)
    total /= len(sample)
    mixed = (total[1] + total[2]) / 2
    return np.stack([total[0], mixed, total[3], total[0] - mixed])


def estimates(raw, blocks):
    fits = raw[:, 1:25].reshape(4, 6, 4)[:, blocks]
    return np.column_stack([fits.mean(axis=(1, 2)), raw[:, 0], raw[:, 25:]])


def results(qwen, gemma=None, n=N, seed=SEED):
    raw = np.concatenate([qwen, gemma]) if gemma is not None else qwen
    if len(qwen) != 25 or len(raw) not in (25, 26):
        raise ValueError("Missing model conditions")
    labels = ["adapters", "qwen_base"]
    if gemma is not None:
        labels.append("gemma_base")
    mean = estimates(paired(raw, np.arange(240)), np.arange(6))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        blocks = rng.integers(6, size=6)
        sample = target_sample(rng)
        draws.append(estimates(paired(raw, sample), blocks))
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    for j, label in enumerate(labels):
        for i, condition in enumerate(
            ("aligned", "mixed", "opposed", "aligned_minus_mixed")
        ):
            yield {
                "model": label,
                "calibration": condition,
                "mean_pp": mean[i, j],
                "lower": lower[i, j],
                "upper": upper[i, j],
                "draws": n,
                "seed": seed,
            }


def report(out, qwen, gemma=None, n=N):
    save(out / "composition.csv", results(qwen, gemma, n=n))
