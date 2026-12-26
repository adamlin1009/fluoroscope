"""Recount the 25-label audit from complete ballots with a second implementation.

No code from the voting studies is imported. Use only NumPy, the saved ordinal
votes and references, and the prior ordering. Compare decisions and summaries
after computing them. This is an internal cross-check by the same investigator.
"""

import argparse
import csv
from functools import cache
from itertools import combinations, product
from pathlib import Path

import numpy as np

ROOT = Path("docs/research")
BITS = 2 ** np.arange(5)
WORDS = np.arange(32)
VOTERS = (WORDS[:, None] & BITS) > 0


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def functions():
    # Enumerate 3,125 positive weight vectors. Exclude any with a ballot tie.
    w = np.array(list(product(range(1, 6), repeat=5)))
    margin = (2 * VOTERS.astype(int) - 1) @ w.T
    truth = np.unique(margin[:, (margin != 0).all(axis=0)] > 0, axis=1)
    small = [
        sum(1 << i for i in subset)
        for k in (1, 2)
        for subset in combinations(range(5), k)
    ]
    widths = truth[small].sum(axis=0)
    order = np.lexsort((2 ** np.arange(15) @ truth[small], widths))
    if truth.shape != (32, 81) or not np.array_equal(truth[::-1], ~truth):
        raise ArithmeticError("Unexpected weight enumeration")
    return truth[:, order], widths[order]


def cost_by_splits(truth, pilot, hold):
    """Choose on pilot counts alone, record the calling cost on other frequencies.

    Pass two values up each branch so the evaluation labels never choose a query.
    For each tree we also solve over *all* free next votes, including irrelevant
    questions, and require the same minimum as the tie convention using live bits.
    """
    pilot = pilot + pilot[:, ::-1]
    hold = (hold + hold[:, ::-1]) / 2

    @cache
    def solve(subset):
        words = np.array(subset)
        live = np.ptp(truth[words].astype(int), axis=0) > 0
        t, r = len(pilot), truth.shape[1]
        if not live.any():
            return np.zeros((t, r), int), np.zeros((t, r))
        unrestricted = np.full((t, r), 10**8)
        cheapest = unrestricted.copy()
        realized = np.zeros_like(cheapest, dtype=float)
        for bit in BITS:
            no = words[words & bit == 0]
            if not len(no) or len(no) == len(words):
                continue
            yes = no + bit
            a, b = solve(tuple(no))
            c, d = solve(tuple(yes))
            unrestricted = np.minimum(unrestricted, a + c)
            relevant = np.any(truth[no] != truth[yes], axis=0)
            choose = (a + c < cheapest) & relevant
            cheapest = np.where(choose, a + c, cheapest)
            realized = np.where(choose, b + d, realized)
        if not np.array_equal(unrestricted[:, live], cheapest[:, live]):
            raise ArithmeticError("Nonessential query advantage")
        return (
            np.where(live, cheapest + pilot[:, words].sum(axis=1)[:, None], 0),
            np.where(live, realized + hold[:, words].sum(axis=1)[:, None], 0),
        )

    pair = solve(tuple(range(32)))
    solve.cache_clear()
    return pair


def votes(root, phase):
    rows = read(root / f"{phase}_votes.csv")
    truth = np.array([int(r["reference"]) for r in read(root / f"{phase}_labels.csv")])
    names = [r["model"] for r in rows]
    if "ordering" in rows[0]:
        rank = np.array([list(r["ordering"]) for r in rows], int).reshape(
            len(rows), len(truth), -1
        )
        correct = rank[:, np.arange(len(truth)), truth]
        other = rank[:, np.arange(rank.shape[2]) != truth[:, None]].reshape(
            len(names), len(truth), -1
        )
        return names, (correct[:, :, None] > other).reshape(len(names), -1).T.astype(
            int
        )
    raw = np.array([list(r["votes"]) for r in rows]).T
    return names, np.where(raw == "T", 2, raw == truth.astype(str)[:, None]).astype(int)


def ballot_table(a):
    """Independent fair tie resolutions per uncertain judge."""
    ok = (a != 2).all(axis=1)
    counts = np.bincount(a[ok] @ BITS, minlength=32).astype(float)
    for row in a[~ok]:
        words = np.flatnonzero(((VOTERS == row) | (row == 2)).all(axis=1))
        counts[words] += 1 / len(words)
    if counts.sum() != len(a):
        raise ArithmeticError("Lost ballots")
    return counts / len(a)


def recount(inputs, targets, price, spent, src, j, truth, widths):
    stanford = src == "shp"
    n = len(inputs)
    words = inputs[(inputs > 0) & (inputs < 31)]
    seed, reps = (97101, 16384) if stanford else (96101, 4096)
    rng = np.random.default_rng([seed, j])
    ordered = rng.permuted(
        np.tile(np.arange(len(words), dtype=np.int32), (reps, 1)), axis=1
    )
    sample = words[ordered[:, :25]]
    del ordered
    offset = 32 * np.arange(reps)[:, None]
    freq = np.bincount((offset + sample).ravel(), minlength=reps * 32).reshape(reps, 32)
    agreement = freq.astype(float) @ truth
    correct = VOTERS[sample].sum(axis=1)
    members = np.array(
        [
            int(np.flatnonzero((truth == v[:, None]).all(axis=0)).item())
            for v in VOTERS.T
        ]
    )
    if not np.array_equal(agreement[:, members], correct):
        raise ArithmeticError("Wrong member order")
    panels = np.ones(81, bool)
    panels[members] = False
    highest = agreement.max(axis=1, keepdims=True)
    allowed = agreement == highest

    def choose(allowed):
        if stanford:
            return allowed
        return np.arange(allowed.shape[1]) == np.argmax(allowed, axis=1, keepdims=True)

    def least(mask, value):
        return mask & (
            value == np.min(np.where(mask, value, np.inf), axis=1, keepdims=True)
        )

    original = choose(least(allowed, widths))
    low = choose(least(least(allowed, price), widths))
    best = choose(correct == correct.max(axis=1, keepdims=True))
    # Compare literal winner sets to the decision arrays before averaging any scores.
    block = np.hstack([np.packbits(a, axis=1) for a in (allowed, original, low, best)])
    pilot_gap = agreement[:, panels].max(axis=1) - correct.max(axis=1)
    spare = VOTERS[words].sum(axis=0) - correct
    matched = 2 * np.ptp(correct, axis=1) * len(words) <= 5 * n
    reserved = np.ptp(spare, axis=1) * len(words) <= n * (len(words) - 25) / 10
    masks = {
        "all": np.ones(reps, bool),
        "close": matched,
        "wide": ~matched,
        "single_strict": pilot_gap < 0,
        "tied": pilot_gap == 0,
        "panel_strict": pilot_gap > 0,
        "remaining_close": reserved,
        "remaining_wide": ~reserved,
    }
    values = targets @ truth * 100

    def avg(a, v):
        return (a @ v) / a.sum(axis=1)

    single = avg(best, values[members])
    weighted = avg(original, values)
    bill = avg(original, spent)
    metrics = {
        "mass": np.ones(reps),
        "multiple": allowed.sum(axis=1) > 1,
        "single": single,
        "weighted": weighted,
        "cheap": avg(low, values),
        "delegate": np.where(pilot_gap > 0, weighted, single),
        "weighted_calls": bill,
        "cheap_calls": avg(low, spent),
        "delegate_calls": np.where(pilot_gap > 0, bill, 1),
    }
    return block, {
        g: {k: float(v[mask].sum() / reps) for k, v in metrics.items()}
        for g, mask in masks.items()
    }


def run(fitted, point):
    truth, widths = functions()
    rows = {
        (r["source"], int(r["team"]), r["group"]): r
        for r in read(point / "team_sums.csv")
        if r["budget"] == "25"
    }
    for src, folder in [("rb2", "monotone"), ("shp", "local-information")]:
        root = ROOT / folder
        names, train = votes(root / "votes", "pilot")
        others, test = votes(root / "votes", "evaluation")
        if names != others or train.max() > 1:
            raise ValueError("Invalid archive")
        prior = (
            names
            if src == "rb2"
            else [r["model"] for r in read(root / "prior/order.csv")]
        )
        teams = [
            sorted(t, key=lambda k: prior.index(names[k]))
            for t in combinations(range(len(names)), 5)
            if len({names[i].partition("/")[0] for i in t}) == 5
        ]
        inputs = np.stack([train[:, t] @ BITS for t in teams])
        targets = np.stack([ballot_table(test[:, t]) for t in teams])
        hist = np.stack([np.bincount(w, minlength=32) for w in inputs])
        price, calls = cost_by_splits(truth, hist, targets)
        n = 0
        for j in range(len(teams)):
            block, expected = recount(
                inputs[j], targets[j], price[j], calls[j], src, j, truth, widths
            )
            with np.load(fitted / f"{src}-{j}-25.npz", allow_pickle=False) as loaded:
                np.testing.assert_array_equal(block, loaded["a"][0, :, :34])
            n += len(block)
            for g, metrics in expected.items():
                row = rows.pop((src, j, g))
                np.testing.assert_allclose(
                    list(metrics.values()),
                    [float(row[k]) for k in metrics],
                    rtol=0,
                    atol=1e-9,
                )
        print(
            src,
            len(teams),
            "teams",
            n,
            "draws verified against complete ballots",
            flush=True,
        )
    if rows:
        raise ValueError("Extra output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fitted", type=Path)
    parser.add_argument("point", type=Path)
    opt = parser.parse_args()
    run(opt.fitted, opt.point)
