"""Guard an incumbent by expanding its release requirements. Exploratory.

A veto changes the live action and buys extra adjudications. This is outside
both the hard three-vote experiment and completion on original handoffs only.
"""

from itertools import combinations
from math import comb

import numpy as np

from .feedback import NEW, OLD, release


def trigger_rate(k, r):
    """Detection probability with r of three alternative votes on a proposal."""
    if not 1 <= r <= 3 or not 0 <= k <= 3:
        raise ValueError("invalid screen")
    return 1 - comb(3 - k, r) / comb(3, r)


def q_given_key(old, all_new, weight, r):
    """Only called after handoff. r=0 denotes unselective audits."""
    if not 0 < weight <= 1 or r not in range(4) or all_new.shape != (len(old), 3):
        raise ValueError("invalid probability or screen")
    if r == 0:
        a = np.ones(len(old))
    else:
        k = np.sum(all_new != old[:, None], axis=1)
        a = np.array([trigger_rate(i, r) for i in range(4)])[k]
    return np.where(old < 0, 1.0, weight * a)


def log_score(old, all_new, label, weight, r):
    """Every handoff is completed, all releases contribute zero outside this log."""
    if label.shape != old.shape or np.any(label < 0):
        raise ValueError("handoff key required")
    p = q_given_key(old, all_new, weight, r)
    if np.any(p <= 0):
        raise ValueError("impossible handoff")
    new = release(all_new)
    delta = ((new >= 0) & (new != label)).astype(int) - ((old >= 0) & (old != label))
    return delta / p


def arms(r, weight):
    """Assignment is before the input. No arm consults the key to choose."""
    if r not in range(4) or not 0 < weight <= 1:
        raise ValueError("invalid arm")
    if weight < 1:
        yield None, 1 - weight
    for a in combinations(NEW, r):
        yield a, weight / comb(3, r)


def simulate_arm(bank, arm, weight, r):
    old = bank.actions(OLD)
    if arm is None:
        eligible = np.zeros(bank.n, bool)
    elif r == 0:
        eligible = old >= 0
    else:
        eligible = (old >= 0) & np.any(bank.votes[:, arm] != old[:, None], axis=1)
    routine = old < 0
    mask = routine | eligible
    # old runs on everyone. A screen is only run on a provisional release.
    initial = r * (~routine) * (arm is not None)
    deferred = 3 * routine + (3 - r) * eligible
    z = np.zeros(bank.n)
    z[mask] = log_score(
        old[mask], bank.votes[mask][:, NEW], bank.truth[mask], weight, r
    )
    avoided = np.zeros_like(eligible)
    avoided[eligible] = old[eligible] != bank.truth[eligible]
    return np.column_stack(
        (z, initial, deferred, mask, eligible, avoided, eligible & ~avoided)
    )


def profile(bank, r, weight=1.0):
    branch = list(arms(r, weight))
    p = np.array([prob for _, prob in branch])
    observed = np.array([simulate_arm(bank, k, weight, r) for k, _ in branch])
    z = observed[:, :, 0]
    d = bank.change()
    np.testing.assert_allclose(p @ z, d, atol=1e-11, rtol=0)
    _, screen, deferred, labels, extra, avoided, lost = p @ observed.mean(axis=1)
    sd2 = float(p @ np.sum(bank.scaled((z - d).T) ** 2, axis=0) / bank.g**2)
    coef = float(p @ (z * z).mean(axis=1) - d.mean() ** 2)
    handoffs = (bank.actions(OLD) < 0).mean()
    extra_calls = screen + deferred - 3 * handoffs
    cost = 0.01 * (3 + screen + deferred) + labels
    return {
        "r": r,
        "weight": weight,
        "old_handoff": handoffs,
        "delta": d.mean(),
        "coefficient": coef,
        "assignment_sd": np.sqrt(sd2),
        "fresh_se": np.sqrt(sd2 + bank.scaled(d - d.mean()).var(ddof=1) / bank.g),
        "initial": screen,
        "extra_calls": extra_calls,
        "after": deferred,
        "calls": 3 + screen + deferred,
        "routine": labels,
        "added_reviews": extra,
        "prevented": avoided,
        "correct_lost": lost,
        "price": cost,
        "extra_price": 0.01 * extra_calls + extra,
        "loss_delta": extra + 0.01 * (screen + deferred) - 100 * avoided,
    }


def prices(bank):
    """Matching uses aggregate expected expenditure on that bank, never a live cap."""
    full = [profile(bank, r) for r in range(4)]
    for r in (1, 2, 3):
        yield {"comparison": "full", "match": "self", "feasible": True, **full[r]}
    for t in (0.1, 1.0):
        ref = profile(bank, 1, t)
        tag = "one_10" if t == 0.1 else "one_all"
        yield {"comparison": tag, "match": "self", "feasible": True, **ref}
        for r in (0, 2, 3):
            for metric in ("initial", "added_reviews", "extra_price"):
                if not r and metric == "initial":
                    continue
                top = full[r][metric]
                if top < 1e-12 or ref[metric] < 1e-12:
                    # A zero-cost cap cannot identify every possible law.
                    continue
                weight = ref[metric] / top
                row = profile(bank, r, min(1.0, weight))
                yield {
                    "comparison": tag,
                    "match": metric,
                    "feasible": weight <= 1 + 1e-10,
                    **row,
                }


def sign_probability(items, groups):
    """Independent uniform columns per group. Return strict sign probabilities."""
    totals = np.zeros((groups.max() + 1, items.shape[1]), int)
    np.add.at(totals, groups, items)
    lo = int(totals.min(axis=1).sum())
    pmf = np.array([1.0])
    for row in totals[totals.min(1) != totals.max(1)]:
        pmf = np.convolve(pmf, np.bincount(row - row.min()) / len(row))
    if not abs(pmf.sum() - 1) < 1e-10:
        raise ArithmeticError("lost mass")
    x = lo + np.arange(len(pmf))
    return float(pmf[x < 0].sum()), float(pmf[x > 0].sum())


def certify(bank):
    """Logical batch endpoints. Any unlabelled approval has D in [-1,0] for r<3."""
    old = bank.actions(OLD)
    d = bank.change().astype(int)
    for r in (1, 2, 3):
        lows = []
        highs = []
        for a, _ in arms(r, 1.0):
            eligible = (old < 0) | np.any(bank.votes[:, a] != old[:, None], axis=1)
            known = np.zeros(bank.n, int)
            new = release(bank.votes[eligible][:, NEW])
            y = bank.truth[eligible]
            known[eligible] = ((new >= 0) & (new != y)).astype(int) - (
                (old[eligible] >= 0) & (old[eligible] != y)
            )
            highs.append(known)
            lows.append(known - (~eligible) * (r < 3))
        lo = np.column_stack(lows)
        hi = np.column_stack(highs)
        if (hi < d[:, None]).any() or (lo > d[:, None]).any():
            raise ArithmeticError("invalid interval")
        keep = sign_probability(lo, bank.group)[1]
        switch = sign_probability(hi, bank.group)[0]
        if (d.sum() >= 0 and switch) or (d.sum() <= 0 and keep):
            raise ArithmeticError("false certificate")
        yield {
            "r": r,
            "n": bank.n,
            "delta": d.mean(),
            "positive": int((d > 0).sum()),
            "negative": int((d < 0).sum()),
            "mean_low": lo.mean(),
            "mean_high": hi.mean(),
            "choose_old": keep,
            "choose_new": switch,
            "inconclusive": max(0, 1 - keep - switch),
        }


def upper_partial(old, partial, label):
    """Sharp upper for the oriented change on a guarded batch, no completed N needed."""
    provisional = release(partial)
    sent = (old < 0) | (provisional != old)
    if np.any(label[~sent] != -1) or np.any(label[sent] < 0):
        raise ValueError("veto log mismatch")
    bound = np.zeros(len(old), int)
    bound[sent] = (
        (provisional[sent] >= 0) & (provisional[sent] != label[sent])
    ).astype(int) - ((old[sent] >= 0) & (old[sent] != label[sent]))
    return bound


def minimal(bank):
    from .comparators import expose

    old = bank.actions(OLD)
    d = bank.change()
    for r in (1, 2, 3):
        data = []
        for a, _ in arms(r, 1.0):
            v = bank.votes[:, a]
            y = expose(bank.truth, (old < 0) | (old != release(v)))
            u = upper_partial(old, v, y)
            if np.any(u < d):
                raise ArithmeticError("invalid simple upper bound")
            data.append(u)
        u = np.column_stack(data)
        yield {
            "r": r,
            "n": bank.n,
            "calls": 3 + r,
            "mean_upper": u.mean(),
            "p_certifies_new": sign_probability(u, bank.group)[0],
        }
