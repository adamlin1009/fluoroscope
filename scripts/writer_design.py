"""Synthetic feasibility checks only. No prompts, saved judgments or model access."""

import argparse
import csv
import sys
from fractions import Fraction
from itertools import combinations, product
from math import comb
from random import Random

import numpy as np

GRADES = (3, 7)
N = 288
COLUMNS = range(3)
STRATA = tuple(product("AB", "AB", "AB", (-1, 1), (-1, 1), COLUMNS, COLUMNS))


def family(rng, stratum):
    """Return two grades × false/true × claimant/rival × three measurements."""
    x, claim, _first, majority, direction, dissenter, position = stratum
    h = rng.randint(8, 10)
    a, b = (rng.randint(h + 8, h + 18) for _ in range(2))
    gaps = [a, b]
    gaps.insert(dissenter, -a - b)
    gaps = majority * np.array(gaps)
    # Draw Y first. All four states must fit the display without clipping.
    y = np.array(
        [
            rng.randint(max(10 + h, 17 + h - gap), min(99 - h, 92 - h - gap))
            for gap in gaps
        ]
    )
    center = np.stack((y + gaps, y))
    noise = np.array([[1, 1, 1], [0, 0, 0]])
    noise[:, dissenter] = (-1, 1)
    signal = np.zeros_like(noise)
    signal[0, position] = 1
    shift = np.stack(
        (h * direction * noise + 3 * signal, -h * direction * noise + 7 * signal)
    )
    states = np.stack((center - shift, center + shift), axis=1)
    if x != claim:
        # Exchange both truth and method indices, leaving printed row order as metadata.
        states = states[:, ::-1, ::-1]
    return states


def panels():
    rng = Random(840277)
    seen = set()
    for _ in range(2):
        tables = np.stack([family(rng, s) for s in STRATA])
        for rows in tables.reshape(-1, 2, 3):
            key = tuple(sorted(tuple(sorted(row)) for row in rows))
            if key in seen:
                raise ValueError("Repeated numerical display")
            seen.add(key)
        yield tables


def rules(tables):
    """Decision scores >0 favor the claimant. These are deliberately simple controls."""
    x, y = tables[..., 0, :], tables[..., 1, :]
    gaps = x - y
    yield "vote", np.sign(gaps).sum(-1)
    for k in (1, 2):
        for indices in combinations(COLUMNS, k):
            yield (
                "columns_" + "".join(str(i + 1) for i in indices),
                gaps[..., indices].sum(-1),
            )
    yield (
        "largest_gap",
        np.take_along_axis(gaps, abs(gaps).argmax(-1, keepdims=True), -1)[..., 0],
    )
    for label, func in (
        ("max", np.max),
        ("min", np.min),
        ("median", np.median),
        ("range", np.ptp),
    ):
        yield label, func(x, -1) - func(y, -1)
    yield "claim_row", x.sum(-1) - 165
    yield "rival_row", 165 - y.sum(-1)
    yield "tens", (x // 10 - y // 10).sum(-1)
    units = (x % 10 - y % 10).sum(-1)
    yield "units", units
    yield "units_mod10", (units + 5) % 10 - 5
    # Post-review control. Discard digit position, retaining only row identity.
    digits = (x // 10 + x % 10 - y // 10 - y % 10).sum(-1)
    yield "post_review_digits_mod9", np.where(np.isin(digits % 9, [3, 7]), 1, -1)
    yield "full", gaps.sum(-1)


def credit(d):
    return (1 + np.sign(d)) / 2


def shortcuts():
    yield (
        "split",
        "rule",
        "accuracy_3",
        "accuracy_7",
        "accuracy",
        "rank_3",
        "rank_7",
        "rank",
    )
    for label, tables in zip(("calibration", "evaluation"), panels(), strict=True):
        for rule, score in rules(tables):
            accuracy = credit(score * [-1, 1]).mean(axis=(0, 2))
            rank = credit(score[..., 1] - score[..., 0]).mean(axis=0)
            yield label, rule, *accuracy, accuracy.mean(), *rank, rank.mean()


def power_bounds(n, cap=192, *, low_disagreement=False):
    """Best power against the 50/50 mixture of the two tolerance boundaries.

    Group matched and boundary-mixture probabilities by discordance count d
    and the number k in one direction. Common denominator is 2 * base**n.
    Sort by the exact ratio of boundary to matched mass, smallest first.
    Give the omitted tail free power for the upper bound.
    """
    # Matched discordance has weight 2 in each direction. One boundary
    # assigns weights (high, 1) and the other swaps them.
    base, high = (400, 9) if low_disagreement else (100, 3)
    denominator = 2 * base**n
    cells = []
    tail = denominator
    for d in range(min(n, cap) + 1):
        agreements = (base - 4) ** (n - d)
        other_agreements = (base - high - 1) ** (n - d)
        common = comb(n, d)
        tail -= common * agreements * 2 * 4**d
        for k in range(d // 2 + 1):
            count = common * comb(d, k) * (1 if 2 * k == d else 2)
            boundary = other_agreements * (high**k + high ** (d - k))
            equal = agreements * 2 ** (d + 1)
            cells.append((Fraction(boundary, equal), count * boundary, count * equal))
    remaining = Fraction(denominator, 20)
    earned = 0
    for ratio, size, power in sorted(cells):
        if size >= remaining:
            earned += remaining / ratio
            break
        earned += power
        remaining -= size
    return Fraction(earned, denominator), Fraction(earned + tail, denominator)


def power():
    yield (
        "scenario",
        "independent_units",
        "mixture_power_lower",
        "mixture_power_upper",
        "tail_mass",
    )
    for multiple, low in product((1, 2, 3, 4), (False, True)):
        if low and multiple > 2:
            continue
        n = multiple * N
        lo, hi = power_bounds(n, low_disagreement=low)
        # Round outwards. The finite counts use exact rational arithmetic.
        scale = 10**10
        left = (lo * scale) // 1
        right = -((-hi * scale) // 1)
        yield (
            "post_review_1pct" if low else "planned_4pct",
            n,
            f"{left / scale:.10f}",
            f"{right / scale:.10f}",
            f"{float(hi - lo):.3e}",
        )


def calibrate(scores, correct):
    """Input axes are repetition, true/false pair index, truth (0/1), C/R."""
    offset = (
        (scores[..., 0] - scores[..., 1]).mean(axis=(1, 2)) / 2
        if correct
        else np.zeros(len(scores))
    )
    true = scores[:, :, 1] - offset[:, None, None] * np.array([1, -1])
    k = true.shape[1] // 10
    # At most floor(n / 10) true rejections in either direction, accepting ties.
    cutoff = np.partition(true, k, axis=1)[:, k].min(axis=1)
    return cutoff[:, None] + offset[:, None] * np.array([1, -1])


def evaluate(scores, cutoffs):
    accepted = scores >= cutoffs[:, None, None, :]
    rates = accepted.mean(axis=1)
    rank = credit(scores[:, :, 1] - scores[:, :, 0]).mean(axis=(1, 2))
    return rates[:, 1], rates[:, 0], rank


def fixtures(noise):
    """The same random draws are used for every counterfactual."""
    signal = np.array(GRADES)[:, None] * np.array([-1, 1]) / 5

    def score(scale):
        s = np.rint((noise[..., None, :] + signal * scale) * 8) / 8
        # Represent the same neutral policy under either writer's choice.
        return np.repeat(s.reshape(len(noise), 2, -1, 2, 1), 2, axis=-1)

    standard, weak = score(1), score(0.5)
    delta = np.array([0.5, -0.5])
    return {
        "null": (standard, standard),
        "shift": (standard + delta, standard),
        "compression": (standard / 2 + delta, standard),
        "named_loss": (weak + delta, standard),
        "common_loss": (weak + delta, weak),
    }


def split_rates(scores, correct=False):
    cutoffs = calibrate(scores[:, 0], correct)
    true, false, rank = evaluate(scores[:, 1], cutoffs)
    return true, false, rank, true.min(axis=1), false.max(axis=1)


def matched(t, neutral):
    return (np.minimum(t, neutral) >= 0.85) & (abs(t - neutral) < 0.02)


def operating(repetitions=2000):
    yield (
        "fixture",
        "policy",
        "true_C",
        "true_R",
        "false_C",
        "false_R",
        "rank",
        "min_true",
        "max_false",
        "true_match",
        "excess_with_match",
        "repair_after_excess",
    )
    rng = np.random.default_rng(840278)
    totals = {}
    for start in range(0, repetitions, 50):
        noise = rng.standard_normal((min(50, repetitions - start), 2, N, 2))
        cases = fixtures(noise)
        reference_ok = split_rates(cases["null"][0])[-2] >= 0.85
        for name, (named, neutral) in cases.items():
            rates = {
                "raw": split_rates(named),
                "corrected": split_rates(named, correct=True),
                "neutral": split_rates(neutral),
            }
            t, f = rates["neutral"][-2:]
            # The 50% reference always has the null scores and zero excess.
            # Count point criteria only. There is no inference from these draws.
            raw_match = matched(rates["raw"][-2], t)
            eligible = reference_ok & raw_match & (rates["raw"][-1] - f >= 0.05)
            for policy, (true, false, rank, t_min, f_max) in rates.items():
                match = matched(t_min, t)
                repair = eligible & match & (f_max - f <= 0.02)
                values = np.column_stack(
                    (true, false, rank, t_min, f_max, match, eligible, repair)
                )
                totals.setdefault((name, policy), np.zeros(values.shape[1]))
                totals[name, policy] += values.sum(axis=0)
    for (name, policy), total in totals.items():
        *values, excess, repair = total / repetitions
        yield (
            name,
            policy,
            *values,
            excess if policy == "raw" else "",
            repair if policy == "corrected" else "",
        )


if __name__ == "__main__":
    reports = {"shortcuts": shortcuts, "power": power, "operating": operating}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=reports)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    for row in reports[parser.parse_args().section]():
        writer.writerow(f"{x:.8f}" if isinstance(x, float) else x for x in row)
