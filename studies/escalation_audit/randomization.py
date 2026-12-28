"""Sampling without replacement on whole groups. No reference labels at estimation."""

from dataclasses import dataclass

import numpy as np

from .design import split_integer
from .feedback import NEW

Z95 = 1.959963984540054
BUDGETS = ("all", "three", "pilot", "price")
TRIALS = 5000


def interval(mean, var, upper_mean, upper_var, z=Z95):
    """Normal approximation for comparison only. No precision from a constant sample."""
    low = mean - z * np.sqrt(np.maximum(0, var))
    high = upper_mean + z * np.sqrt(np.maximum(0, upper_var))
    return np.where(var <= 1e-20, -1.0, low), np.where(upper_var <= 1e-20, 1.0, high)


def estimate(blocks, z=Z95):
    """One array of signed observable cluster terms per allocated panel.

    A block is (midpoint, unresolved radius). All observations, including
    automatic zeros, stay in the denominator. No bank or scoring key here.
    """
    stats = np.zeros(4)
    for m, r in blocks:
        if len(m) < 2 or m.shape != r.shape or m.ndim != 1 or np.any(r < 0):
            raise ValueError("invalid block")
        stats += np.array(
            [
                (m - r).mean(),
                (m - r).var(ddof=1) / len(m),
                (m + r).mean(),
                (m + r).var(ddof=1) / len(m),
            ]
        )
    lo, hi = interval(*stats, z=z)
    return float((stats[0] + stats[2]) / 2), float(lo), float(hi)


def report(center, lo, hi, truth):
    """The scoring oracle sees only final estimates and intervals plus target."""
    old = lo > 1e-12
    new = hi < -1e-12
    if (old & new).any():
        raise ArithmeticError("inverted confidence limits")
    choose = old | new
    ok = (old & (truth > 1e-12)) | (new & (truth < -1e-12))
    wrong = choose & ~ok

    def mean(x):
        return float(np.mean(x))

    regret = abs(truth) * (1 - mean(new) if truth < 0 else mean(new))
    return {
        "delta": truth,
        "mean": mean(center),
        "bias": mean(center) - truth,
        "abs_bias": abs(mean(center) - truth),
        "mae": mean(abs(center - truth)),
        "sd": float(np.std(center, ddof=1)),
        "coverage": mean((lo <= truth + 1e-12) & (truth <= hi + 1e-12)),
        "decisive": mean(ok),
        "wrong": mean(wrong),
        "undecided": mean(~choose),
        "wrong_given_decision": (mean(wrong) / mean(choose) if choose.any() else None),
        "retain_old_regret": regret,
        "direction": mean(center * np.sign(truth) > 1e-12),
    }


def finite_variance(values, ns):
    """Exact conditional assignment variance for clustered, disjoint SRS arms."""
    g = values.shape[1]
    v = sum(x.var(ddof=1) / n for x, n in zip(values, ns, strict=True))
    return max(0.0, float(v - values.sum(axis=0).var(ddof=1) / g))


@dataclass
class Allocation:
    name: str
    groups: int
    ns: np.ndarray
    tags: list

    def __post_init__(self):
        if self.ns.sum() > self.groups or self.ns.min() < 2:
            raise ValueError("budget too small")


def budget_floor(x):
    """Avoid losing a whole source to 3.0000000000000004 model calls."""
    return int(np.floor(x + 1e-10))


def allocations(bank, profiles):
    result = []
    for k, p in profiles.items():
        cap = bank.g
        if p.new != NEW:
            caps = {
                "all": cap,
                "three": min(cap, budget_floor(cap * 3 / p.resources()["calls"])),
            }
        else:
            pilot = profiles["bridge"].resources()
            caps = {
                "all": cap,
                "three": budget_floor(cap * 3 / p.resources()["calls"]),
                "pilot": budget_floor(cap * pilot["calls"] / p.resources()["calls"]),
                "price": budget_floor(cap * pilot["price"] / p.resources()["price"]),
            }
        seen = {}
        for tag, n in caps.items():
            n = min(cap, n)
            if n < 2 * len(p.p):
                continue
            # Price match is in expectation. Leave one group out if rounding
            # pushes the total above the cap. Quotas always stay positive.
            while n >= 2 * len(p.p):
                ns = split_integer(n, p.p)
                a = p.resources(ns / n)
                key = "price" if tag == "price" else "calls"
                target = (
                    3 if tag == "three" else (np.inf if tag == "all" else pilot[key])
                )
                if a[key] * n / cap <= target + 1e-10:
                    break
                n -= 1
            else:
                continue
            if n not in seen:
                seen[n] = Allocation(k, cap, ns, [])
                result.append(seen[n])
            seen[n].tags.append(tag)
    return result


def permuted_estimates(perm, values, radii, ns):
    """Only indexed feedback from each chosen arm is passed to the moments."""
    total = len(perm)
    a = np.zeros(total)
    b = np.zeros(total)
    va = np.zeros(total)
    vb = np.zeros(total)
    start = 0
    bounded = np.any(radii)
    for j, n in enumerate(ns):
        ix = perm[:, start : start + n]
        x = values[j, ix]
        if bounded:
            r = radii[j, ix]
            y = x + r
            b += y.mean(axis=1)
            vb += y.var(axis=1, ddof=1) / n
            x = x - r
        a += x.mean(axis=1)
        va += x.var(axis=1, ddof=1) / n
        start += n
    if not bounded:
        b = a
        vb = va
    lo, hi = interval(a, va, b, vb)
    return np.stack(((a + b) / 2, lo, hi), axis=1)


def partial_replay(bank, profiles, seed, reps=TRIALS):
    """One common permutation per trial for all designs. Monte Carlo, not new data."""
    rng = np.random.default_rng(seed)
    choices = allocations(bank, profiles)
    values = {
        k: (bank.scaled(p.value.T).T, bank.scaled(p.radius.T).T)
        for k, p in profiles.items()
    }
    results = np.empty((len(choices), reps, 3))
    for i in range(0, reps, 128):
        count = min(reps - i, 128)
        order = rng.permuted(np.tile(np.arange(bank.g), (count, 1)), axis=1)
        for j, p in enumerate(choices):
            results[j, i : i + count] = permuted_estimates(order, *values[p.name], p.ns)
    risk = []
    logs = []
    for c, est in zip(choices, results, strict=True):
        p = profiles[c.name]
        delta = bank.change(p.new)
        x, r = values[p.name]
        truth = float(delta.mean())
        stats = report(*est.T, truth)
        g = int(c.ns.sum())
        billed = p.resources(c.ns / g)
        scale = g / bank.g * bank.n
        v = finite_variance(x, c.ns)
        lower, upper = (float((x + sign * r).sum(axis=0).mean()) for sign in (-1, 1))
        # At common N, population sampling adds independent variation of the
        # mean cluster effect. Ratio correction targets an input-weighted law.
        source = bank.scaled(delta - truth)
        fresh = np.sqrt(v + source.var(ddof=1) / bank.g) if not p.interval else None
        info = {
            "design": p.name,
            "access": p.access,
            "change": "shared" if p.new != NEW else "turnover",
            "bank_n": bank.n,
            "bank_groups": bank.g,
            "assigned_groups": g,
            "expected_inputs": scale,
            "allocation": "|".join(map(str, c.ns)),
            "seed": seed,
            "reps": reps,
        }
        priced = {
            k: float(x * scale)
            for k, x in billed.items()
            if k != "wrong" or p.access in ("service", "audit", "shared", "forced")
        }
        for tag in c.tags:
            risk.append(
                dict(
                    **info,
                    budget=tag,
                    ident_low=lower,
                    ident_high=upper,
                    exact_sd=np.sqrt(v),
                    fresh_se=fresh,
                    first=float(est[0, 0]),
                    first_low=float(est[0, 1]),
                    first_high=float(est[0, 2]),
                    **stats,
                )
            )
            logs.append(dict(**info, budget=tag, **priced))
    for new in sorted({p.new for p in profiles.values()}):
        for tag in ("all", "three"):
            truth = float(bank.change(new).mean())
            info = {
                "design": "abstain",
                "access": "neither",
                "change": "shared" if new != NEW else "turnover",
                "bank_n": bank.n,
                "bank_groups": bank.g,
                "assigned_groups": 0,
                "expected_inputs": 0,
                "allocation": "",
                "seed": seed,
                "reps": reps,
                "budget": tag,
            }
            risk.append(
                dict(
                    **info,
                    delta=truth,
                    coverage=1.0,
                    decisive=0.0,
                    wrong=0.0,
                    undecided=1.0,
                    retain_old_regret=max(-truth, 0),
                )
            )
            logs.append(dict(**info, **dict.fromkeys(FIELDS_FOR_ZERO, 0.0)))
    return risk, logs


FIELDS_FOR_ZERO = (
    "calls",
    "routine",
    "labels",
    "extra",
    "analytic",
    "intermediate",
    "middle_reviews",
    "middle_wrong",
    "wrong",
    "joint",
    "conflicts",
    "sequential",
    "price",
    "price_no_routine",
)
