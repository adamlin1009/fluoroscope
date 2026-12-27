"""Post-outcome diagnostic for the adaptive minus matched-random comparison.

Run from the project root using Python with NumPy and SciPy. This reads only
public aggregate histograms and prints JSON. Keep the registered 5,000 draws
and linear percentile endpoints unchanged. This separate calculation asks how
often a fresh Monte Carlo sample from the same empirical law could change the
sign of the lower endpoint. It is not a new population confidence procedure.

Conditional on the bootstrap counts (t, u, z) for disputed, unanimous and
invalid groups, let X and Y sum 6*(distributed correct - writer correct)
among the disputed and unanimous groups respectively. X and Y are independent
conditional on those counts. The refitted random rate is t/(t+u), so the
contrast is (u*X - t*Y)/(6*n*(t+u)), or zero for an empty valid stratum.
We integrate over the multinomial stratum counts and convolve the integer
distributions within each stratum. This evaluates the empirical bootstrap law
deterministically to numerical precision. CDF comparisons use integer cutoffs
and we check the total retained probability after cutting negligible tails.
"""

import json
from itertools import product
from math import fsum
from pathlib import Path

import numpy as np
from scipy.stats import binom

RESULTS = Path(__file__).resolve().parents[1] / "results"
SCALE = 10**12  # CDF arguments are in units of 1e-12 on the proportion scale.
EPS = 100  # Prespecified tolerance of 1e-10 on that scale.
TOL = 1e-11


def convolutions(counts, lo, hi):
    """Index k in the j-fold convolution represents a signed sum of k - 6*j."""
    pmf = counts / counts.sum()
    totals = np.array([1.0])
    saved = {}
    for j in range(hi + 1):
        if j >= lo:
            saved[j] = totals
        totals = np.convolve(totals, pmf)
    return saved


class RateBootstrap:
    """Conditional mixture for independent whole-source resampling."""

    def __init__(self, counts, invalid):
        disputed, unanimous = counts
        valid = int(counts.sum())
        n = valid + invalid
        dt = int(disputed.sum())
        if not 0 < dt < valid:
            raise ValueError("This diagnostic requires both valid strata in the sample")
        # Trim only outer binomial tails. The retained mass is checked below.
        tlo = int(binom.ppf(1e-15, n, dt / n))
        thi = int(binom.ppf(1 - 1e-15, n, dt / n))
        zhi = int(binom.ppf(1 - 1e-15, n, invalid / n))
        xs = convolutions(disputed, tlo, thi)
        ys = convolutions(unanimous, max(0, n - zhi - thi), n - tlo)
        tails = {u: np.r_[np.cumsum(p[::-1])[::-1], 0.0] for u, p in ys.items()}
        self.terms = []
        self.zero = 0.0
        for z in range(zhi + 1):
            nv = n - z
            pz = binom.pmf(z, n, invalid / n)
            support = range(tlo, min(nv, thi) + 1)
            pt = binom.pmf(list(support), nv, dt / valid)
            for t, prob in zip(support, pz * pt, strict=True):
                u = nv - t
                if t == 0 or u == 0:
                    self.zero += prob
                elif prob >= 1e-19:
                    x = np.flatnonzero(xs[t] > 1e-22)
                    self.terms.append(
                        (
                            u * (x - 6 * t),
                            6 * n * nv,
                            t,
                            6 * u,
                            tails[u],
                            prob * xs[t][x],
                        )
                    )
        self.retained = self.cdf(SCALE)
        if abs(self.retained - 1) > TOL:
            raise ArithmeticError(f"Retained mass {self.retained} differs from one")

    def cdf(self, tick):
        """P*(effect <= tick/SCALE), including ties on the support."""
        values = [self.zero if tick >= 0 else 0.0]
        for ux, denominator, t, shift, tail, weight in self.terms:
            # u*X - t*Y is integral. Use floor on the right side, then
            # compute the smallest admissible Y using integer division.
            cutoff = tick * denominator // SCALE
            start = shift - (cutoff - ux) // t
            values.append(weight @ tail[np.clip(start, 0, len(tail) - 1)])
        return fsum(values)

    def quantile_pp(self, q):
        """Left inverse CDF. Bracket the endpoint within 1e-10 pp."""
        a, b = -SCALE, SCALE
        while b - a > 1:
            mid = (a + b) // 2
            if self.cdf(mid) < q:
                a = mid
            else:
                b = mid
        if not self.cdf(a) + TOL < q < self.cdf(b) - TOL:
            raise ArithmeticError("Quantile unresolved at retained precision")
        return 100 * b / SCALE


def check_tiny_sample():
    """Compare to all 5**5 ordered resamples, including empty valid strata."""
    # Each row gives validity, trigger, and signed sixths of review gain.
    rows = [(1, 1, 6), (1, 1, -2), (1, 0, 3), (1, 0, -5), (0, 0, 0)]
    counts = np.zeros((2, 13), int)
    for valid, trigger, gain in rows:
        counts[1 - trigger, gain + 6] += valid
    law = RateBootstrap(counts, 1)
    outcomes = []
    for sample in product(rows, repeat=len(rows)):
        valid = sum(v for v, _, _ in sample)
        triggered = sum(t for _, t, _ in sample)
        total = sum((t * valid - triggered) * gain for _, t, gain in sample)
        outcomes.append((total * SCALE, 6 * len(sample) * max(valid, 1)))
    for tick in (-SCALE // 5, -1, 0, EPS, SCALE // 25, SCALE // 4):
        brute = sum(x <= tick * d for x, d in outcomes) / len(outcomes)
        np.testing.assert_allclose(law.cdf(tick), brute, rtol=0, atol=TOL)


def report(data, complete):
    counts = np.zeros((2, 13), int)
    invalid = 0
    for row in data["adaptive_counts"]:
        if row["correct"] + row["incorrect"] + row["defer"] != 6:
            raise ValueError("Incomplete probability accounting")
        # Each cell appears in two permutations. Zero deferred assignments
        # therefore selects precisely the complete, valid natural grids.
        if complete and row["defer"]:
            continue
        if row["stratum"] == "invalid":
            invalid += row["n"]
            continue
        stratum = ("disputed", "unanimous").index(row["stratum"])
        gain = row["correct"] - 6 * row["writer_correct"]
        counts[stratum, 6 + gain] += row["n"]
    t, u = map(int, counts.sum(axis=1))
    n = t + u + invalid
    x, y = counts @ np.arange(-6, 7)
    estimate = (u * x - t * y) * 100 / (6 * n * (t + u))
    rate = t / (t + u)
    if complete:
        target = data["matched"]["random"]
        expected = [target["n"], target["estimate_rate"], target["effect"]["gain_pp"]]
        registered = target["effect"]["paired_percentiles_pp"]
    else:
        target = data["operational"]
        effect = target["comparisons"]["random"]["correct"]
        expected = [target["n"], target["rate"]["mean"], 100 * effect["mean"]]
        registered = [100 * effect["low"], 100 * effect["high"]]
    np.testing.assert_allclose([n, rate, estimate], expected, rtol=0, atol=TOL)
    law = RateBootstrap(counts, invalid)
    p = law.cdf(0)
    np.testing.assert_allclose(law.cdf(EPS), p, rtol=0, atol=TOL)
    # The linear .025 quantile of 5,000 draws interpolates the 125th and
    # 126th sorted values. >=126 nonpositive draws suffice, >=125 are
    # necessary. For exactly 125 the sign depends on the two neighbors.
    if data["replicates"] != 5000:
        raise ValueError("Expected the registered 5,000 resamples")
    return {
        "n": n,
        "disputed": t,
        "invalid": invalid,
        "rate": rate,
        "adaptive_minus_random_pp": float(estimate),
        "registered_5000_interval_pp": registered,
        "empirical_law_quantiles_pp": [law.quantile_pp(q) for q in (0.025, 0.975)],
        "probability_effect_le_zero": p,
        "probability_5000_draw_lower_endpoint_le_zero_bounds": [
            float(binom.sf(k, 5000, p)) for k in (125, 124)
        ],
        "retained_probability": law.retained,
    }


def diagnostic():
    check_tiny_sample()
    result = {}
    for task in ("tabfact", "boolq"):
        data = json.loads((RESULTS / f"{task}.json").read_text(encoding="utf-8"))
        result[task] = {"all": report(data, False), "complete": report(data, True)}
    return result


if __name__ == "__main__":
    print(json.dumps({"post_outcome_monte_carlo_diagnostic": diagnostic()}, indent=2))
