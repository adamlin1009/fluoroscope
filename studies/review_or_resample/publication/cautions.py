"""Analytical stress cases, not estimated study effects. No research rows are used."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product
from math import ceil

from scipy.stats import binom


def quota_stress(sizes=(420, 1227, 2000), limit=Fraction(1, 10)):
    """CDF near the left tail of the ideal bootstrap, equal-weighted tasks in pp.

    Two zero-gain blocks A and B (ceil(n/10) each) sit above opposite gain
    blocks in the two rankings. Truncate nonnegative partial sums above limit.
    Bound the total error by the chance either gain block cannot fill a quota.
    """
    dist = {Fraction(0): 1.0}
    insuff = 0.0
    details = []
    for n in sizes:
        quota = Fraction(n, 10)
        m = ceil(quota)
        p = m / n
        minor = (n - 2 * m) // 2
        insuff += 2 * binom.cdf(m - 1, n, minor / n)
        # Conditional on A=a, B is Bin(n-a,p/(1-p)).
        # Each key counts the number of places short of a complete quota.
        low = max(0, ceil(quota - limit * n * len(sizes) / 100))
        cells = defaultdict(float)
        for a in range(low, n + 1):
            weight = binom.pmf(a, n, p)
            delta = max(Fraction(0), quota - a)
            cells[delta] += weight * binom.sf(m - 1, n - a, p / (1 - p))
            for b in range(low, min(m, n - a + 1)):
                cells[delta + quota - b] += weight * binom.pmf(b, n - a, p / (1 - p))
        details.append({"n": n, "cover_both": float(cells[0])})
        mixed = defaultdict(float)
        for x, prob in dist.items():
            for deficit, mass in cells.items():
                total = x + 100 * deficit / (n * len(sizes))
                if total <= limit:
                    mixed[total] += prob * mass
        dist = mixed
    running = 0
    for pos, mass in sorted(dist.items()):
        if running + mass - insuff >= 0.025:
            if running + insuff >= 0.025:
                raise ValueError("Insufficient analytic separation")
            return {
                "type": "fabricated",
                "tasks": details,
                "observed_pp": 0,
                "cdf_zero": float(dist[0]),
                "cdf_below": float(running),
                "cdf_at": float(running + mass),
                "ideal_lower_percentile_pp": float(pos),
                "shortage_bound": float(insuff),
            }
        running += mass
    raise ValueError("Increase truncation bound")


def copied_vote():
    """Two readers always disagree. The third copies its assigned vote."""
    bank = (1, 0, 0, 0, 0, 0)
    seen = own = other = keep = share = 0
    for assign in permutations(range(6), 3):
        first = [bank[i] for i in assign]
        rest = [bank[i] for i in range(6) if i not in assign]
        split = len(set(first)) == 2
        switched = len(set(rest)) == 2
        w = int(sum(first) > 1)
        majority = int(1 + 0 + first[2] > 1)
        keep += w
        own += majority if split else w
        other += majority if switched else w
        share += majority
        seen += 1
    return dict(
        stop=keep / seen, own=own / seen, other=other / seen, random=(share + keep) / (2 * seen)
    )


def overlap():
    """Uniform marginal subset lotteries and an attainable maximum on 20 items."""
    v = [set("AB"), set("AC")]
    r = [set(pair) for pair in combinations("BCDE", 2)]
    # Six risk outcomes. Assign each to a value outcome with equal row totals.
    # Edge split for BC and DE can give the same solution. The integral maximum
    # is already the eventwise upper bound.
    best = max(
        sum(len(v[pick] & item) for pick, item in zip(a, r, strict=True)) / len(r)
        for a in product((0, 1), repeat=len(r))
        if sum(a) == 3
    )
    upper = sum(max(len(j & k) for j in v) for k in r) / len(r)
    marginal = sum(min(sum(i in j for j in v) / 2, sum(i in k for k in r) / 6) for i in "ABCDE")
    return dict(marginal=marginal, event_bound=upper, attained=best)


if __name__ == "__main__":
    print(quota_stress())
    print(copied_vote())
    print(overlap())
