"""Check a crossed decimal fixture using integer tenths of a percentage point."""

import csv
import sys
from collections import Counter
from itertools import combinations
from random import Random

import numpy as np

SEEDS = (840279, 840280)
GAPS = tuple(1 + u + v for u in range(90) for v in range(10))


def _center(rng, gaps, low, high):
    """Uniformly draw the rival's entries subject to both rows fitting."""
    rival = np.array(
        [rng.randint(max(low, low - d), min(high, high - d)) for d in gaps]
    )
    return np.stack((rival + gaps, rival))


def family(rng, gap):
    """Each leading layout occurs once with each truth. Pair opposite layouts."""
    order = rng.sample(range(3), 3)
    orientation = rng.choice((-1, 1))

    def profile(leading, remainder):
        coarse = _center(rng, [orientation * d for d in leading], 1, 9)
        # Leave room for ceil(99 / 6) ticks in either direction without a carry.
        fine = _center(rng, [orientation * d for d in remainder], 17, 82)
        center = 100 * coarse + fine
        base, extra = divmod(gap, 6)
        step = np.full(6, base)
        step[rng.sample(range(6), extra)] += 1
        step[3:] *= -1
        return center - step.reshape(2, 3), center + step.reshape(2, 3)

    high_no, high_yes = profile((3, 3, -5), (-34, -33, -33))
    low_no, low_yes = profile((1, 1, -3), (34, 33, 33))
    return np.array([[low_no, high_yes], [high_no, low_yes]])[..., order]


def panel(seed):
    """Axes: draw, crossed pair, false/true, claimant/rival, column."""
    rng = Random(seed)
    return np.stack([family(rng, g) for g in GAPS])


def _residues(tables):
    x, y = tables[..., 0, :], tables[..., 1, :]

    def digits(a):
        return (a // 100 + a // 10 % 10 + a % 10).sum(-1)

    mod9 = (digits(x) - digits(y)) % 9
    mod10 = (x % 10 - y % 10).sum(-1) % 10
    mod100 = (x % 100 - y % 100).sum(-1) % 100
    return {
        "mod9": mod9,
        "mod10": mod10,
        "mod100": mod100,
        "mod9_mod10": 10 * mod9 + mod10,
        "mod9_mod100": 100 * mod9 + mod100,
    }


def verify_balance(tables):
    """Pair exchangeability implies half credit for every score on that key."""
    gap = (tables[..., 0, :] - tables[..., 1, :]).sum(-1)
    if not (gap == np.array(GAPS)[:, None, None] * [-1, 1]).all():
        raise ValueError("Wrong signed gaps")
    digits = tables // 100
    if not np.array_equal(digits[:, :, 0], digits[:, ::-1, 1]):
        raise ValueError("Unbalanced leading layouts")
    for name, key in _residues(tables).items():
        if name == "mod9_mod100":
            continue
        pairs = Counter(map(tuple, key.reshape(-1, 2)))
        if any(pairs[b, a] != n for (a, b), n in pairs.items()):
            raise ValueError(f"Unbalanced paired residues for {name}")


def _lookup(train, test):
    """Predict the more frequent label in each calibration bin, tying at parity."""
    counts = np.bincount(train[..., 1].ravel(), minlength=900)
    counts -= np.bincount(train[..., 0].ravel(), minlength=900)
    return np.sign(counts[test])


def rules(tables, calibration):
    """A positive score favors the claim. Only lookups use calibration labels."""
    x, y = tables[..., 0, :], tables[..., 1, :]
    gaps = x - y
    yield "vote", np.sign(gaps).sum(-1)
    for size in (1, 2):
        for cols in combinations(range(3), size):
            name = "".join(str(i + 1) for i in cols)
            yield f"columns_{name}", gaps[..., cols].sum(-1)
    largest = abs(gaps).argmax(-1, keepdims=True)
    yield "largest_gap", np.take_along_axis(gaps, largest, -1)[..., 0]
    for name, f in (("max", np.max), ("min", np.min), ("median", np.median)):
        yield name, f(x, -1) - f(y, -1)
    yield "claim_row", x.sum(-1) - 1650
    yield "rival_row", 1650 - y.sum(-1)

    tens = (x // 100 - y // 100).sum(-1)
    units = (x // 10 % 10 - y // 10 % 10).sum(-1)
    tenths = (x % 10 - y % 10).sum(-1)
    yield "tens", tens
    yield "units", units
    yield "tenths", tenths
    yield "digit_sum", tens + units + tenths
    yield "integer_truncated", 10 * tens + units
    yield "integer_rounded_even", (np.rint(x / 10) - np.rint(y / 10)).sum(-1)
    lower = 10 * units + tenths
    yield "lower_two", lower
    # The leading gap is always ±1. Dropping it offsets the residue by 100
    # modulo 200, so a residue above 100 identifies every positive margin.
    yield "lower_two_mod200", lower % 200 - 100
    yield "old_mod9", np.where(np.isin((tens + units + tenths) % 9, (3, 7)), 1, -1)
    training = _residues(calibration)
    for name, key in _residues(tables).items():
        yield "lookup_" + name, _lookup(training[name], key)
    yield "full", gaps.sum(-1)


def metrics(score):
    """Give half credit to a tied decision or tied pair."""
    accuracy = (1 + np.sign(score * [-1, 1]).mean()) / 2
    rank = (1 + np.sign(score[..., 1] - score[..., 0]).mean()) / 2
    return accuracy, rank


def report():
    calibration, evaluation = map(panel, SEEDS)
    yield "split", "seed", "rule", "tables", "pairs", "accuracy", "rank", "warning"
    for label, seed, tables in zip(
        ("calibration", "evaluation"), SEEDS, (calibration, evaluation), strict=True
    ):
        verify_balance(tables)
        for name, score in rules(tables, calibration):
            accuracy, rank = metrics(score)
            warn = name != "full" and max(accuracy, 1 - accuracy, rank, 1 - rank) >= 0.8
            yield (
                label,
                seed,
                name,
                score.size,
                score.size // 2,
                f"{accuracy:.8f}",
                f"{rank:.8f}",
                int(warn),
            )


if __name__ == "__main__":
    csv.writer(sys.stdout, lineterminator="\n").writerows(report())
