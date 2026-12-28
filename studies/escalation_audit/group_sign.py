"""Secondary finite-population sign test under independent whole-source assignments.

Use only the logged scalar or the logged outer endpoints at test time.
No outcome-adaptive bet and no repeated peeking at the aggregate.
"""

import itertools
import math

import numpy as np
from scipy.special import logsumexp

from .comparators import Paired, expose, paired_data
from .design import plans
from .feedback import NEW, OLD, Feedback, release
from .profiles import service

BETS = np.array((0.125, 0.25, 0.5, 0.75, 0.95))
SEED = 731800
REPS = 2000


def log_factors(value, bound):
    x = np.asarray(value)
    if (
        not np.isfinite(x).all()
        or not (0 < bound < np.inf)
        or np.max(abs(x), initial=0) > bound + 1e-10
    ):
        raise ValueError("invalid support")
    return np.log1p(BETS[:, None] * (x.ravel() / bound))


def choice(logs):
    # logs is indexed by sign, bet, trial.
    yes = logsumexp(logs, axis=1) >= np.log(40 * len(BETS))
    return yes[0].astype(int) - yes[1].astype(int)


def decide(lower, upper, bound):
    """+1 supports old, -1 supports new, 0 gives no decision."""
    lo, hi = map(np.asarray, (lower, upper))
    if lo.ndim != 1 or lo.shape != hi.shape or not len(lo) or (hi < lo).any():
        raise ValueError("invalid log")
    return int(
        choice(
            np.stack([log_factors(lo, bound).sum(1), log_factors(-hi, bound).sum(1)])
        )
    )


def exact_support(plan):
    """All labelled triples up to equality and invalidity. No test votes in bound."""
    if plan.name == "bridge":
        return 3.0
    v = np.array(list(itertools.product(range(-1, 4), repeat=3)))
    s = np.where(release(v) < 0, 0, -1)
    return max(
        abs(plan.score(Feedback(arm, v, s))).max() / f
        for arm, f in zip(plan.arms, plan.p, strict=True)
    )


def simulate(bank, name, delta, p, lower, upper, bound, seed, reps=REPS, **expense):
    """Integrate by iid draws over potential logs. Test only sees one log per group."""
    p = np.array(p)
    lo, hi = map(np.asarray, (lower, upper))
    if (
        lo.shape != hi.shape
        or lo.shape != (len(p), bank.n)
        or not np.isclose(p.sum(), 1.0)
        or min(p) <= 0
        or (lo > hi).any()
        or (p @ lo - delta > 1e-9).any()
        or (p @ hi - delta < -1e-9).any()
    ):
        raise ValueError("bad group law")
    # Remove groups with all possible log factors exactly one. They stay
    # in every denominator and in the support. This only speeds up the simulator.
    totals = bank.scaled(np.column_stack((lo.T, hi.T))).T
    totals = totals[:, np.any(totals != 0, axis=0)]
    lower, upper = np.split(totals, 2)
    B = bound * np.bincount(bank.group).max() * (bank.g / bank.n)
    g = lower.shape[1]
    scores = np.zeros(reps)
    widths = np.zeros(reps)
    decisions = np.zeros(reps)
    if g:
        factors = np.array([log_factors(lower, B), log_factors(-upper, B)])
        rng = np.random.default_rng(seed)
        mid = ((lower + upper) / 2).ravel()
        radius = ((upper - lower) / 2).ravel()
        for start in range(0, reps, 128):
            out = slice(start, min(reps, start + 128))
            idx = rng.choice(len(p), size=(out.stop - start, g), p=p) * g + np.arange(g)
            logs = np.array([[f[idx].sum(axis=1) for f in arr] for arr in factors])
            decisions[out] = choice(logs)
            scores[out] = mid[idx].sum(axis=1) / bank.g
            widths[out] = radius[idx].sum(axis=1) / bank.g
    truth = delta.mean()
    win = decisions == np.sign(truth)
    pos = decisions != 0
    return dict(
        policy=name,
        n=bank.n,
        groups=bank.g,
        seed=seed,
        draws=reps,
        support=B,
        effect=truth,
        mid=scores.mean(),
        mean_radius=widths.mean(),
        mid_sd=scores.std(ddof=1),
        correct=(win & pos).mean(),
        wrong=(~win & pos).mean(),
        undecided=(~pos).mean(),
        regret=abs(truth)
        * ((decisions != -1).mean() if truth < 0 else (decisions == -1).mean()),
        **expense,
    )


def targeted(bank):
    """Random paired traffic. Audit coins are also shared by group.

    Keys refer to a tenth of ALL changed actions, conflicting releases ONLY, or
    no exceptional labels. Full-bank and half-bank plans are both returned.
    """
    old, new, kind = paired_data(bank)
    change = kind != 0
    joint = (old < 0) | (new < 0)
    conflict = kind == 3

    def logged(mask):
        return Paired(old, new, expose(bank.truth, mask), mask).value()

    # Profiles enumerate only the observations authorized by that branch.
    allchange = logged(change)
    union = logged(joint)
    on_conflict = logged(conflict)
    zero = np.zeros(bank.n)
    for f in (1.0, 0.5):

        def make(name, p, v, r, bound, labels, exception, f=f):
            p = np.array(p) * f
            lo, hi = np.asarray(v) - r, np.asarray(v) + r
            if f < 1.0:
                p = np.r_[p, 1 - f]
                lo = np.vstack([lo, zero])
                hi = np.vstack([hi, zero])
            return (
                name + ("_all" if f == 1 else "_half"),
                p,
                lo / f,
                hi / f,
                bound / f,
                {
                    "calls": 6 * f,
                    "labels": labels.mean() * f,
                    "conflict_buys": exception.mean() * f,
                },
            )

        yield make("paired", [1], [allchange], zero, 1, change, conflict)
        yield make("union", [1], [union], 1.0 * conflict, 1, joint, zero)
        yield make(
            "buy10_change",
            [0.1, 0.9],
            [allchange * 10, zero],
            zero,
            10,
            change * 0.1,
            conflict * 0.1,
        )
        yield make(
            "buy10_conflict",
            [0.1, 0.9],
            [union + 10 * on_conflict, union],
            zero,
            10,
            joint + conflict * 0.1,
            conflict * 0.1,
        )
        # If missing conflict labels may be arbitrary, the remaining interval
        # can still be short. Every unbought conflicting pair contributes [-1,1].
        yield make(
            "bound10_conflict",
            [0.1, 0.9],
            [union + on_conflict, union],
            np.array([zero, conflict]),
            1,
            joint + conflict * 0.1,
            conflict * 0.1,
        )
        # Only the LIVE panel's handoff earns a label. Weight sole releases by two.
        a, b = logged(old < 0), logged(new < 0)
        yield make(
            "live_bounds",
            [0.5, 0.5],
            [a * 2, b * 2],
            1.0 * conflict,
            2,
            ((old < 0) * 0.5 + (new < 0) * 0.5),
            zero,
        )


def anchor(bank):
    """Expected ID region under a hypothetical 10% imperfect escalation reference."""
    a, b, h = paired_data(bank)
    one = (h == 1) | (h == 2)
    k = (h == 3).mean()
    # Only a sole escalator can change the mid-point. Ties on H have D=0.
    label = expose(bank.truth, one)
    changed = label.copy()
    for live, which in [(NEW, 1), (OLD, 2)]:
        v = bank.votes[:, live]
        for i, j in itertools.combinations(range(3), 2):
            mask = (h == which) & (v[:, i] >= 0) & (v[:, i] == v[:, j])
            changed[mask] = v[mask, i]
    before = Paired(a, b, label, one).value()
    after = Paired(a, b, changed, one).value()
    mid = before.mean()
    slope = (after - before).mean()
    out = mid + 0.1 * slope
    # Sensitivity to an arbitrary key on each affected handoff with prob. .1.
    adv_low, adv_high = (
        0.9 * mid - 0.1 * (h == 1).mean(),
        0.9 * mid + 0.1 * (h == 2).mean(),
    )
    return {
        "one": one.mean(),
        "conflict": k,
        "mid": mid,
        "low": mid - k,
        "high": mid + k,
        "perturbed_key": (changed != label).mean() * 0.1,
        "anchored": out,
        "anchor_low": out - k,
        "anchor_high": out + k,
        "adv_low": adv_low - k,
        "adv_high": adv_high + k,
    }


def calibrate(bank, cfg, seed, scenarios):
    delta = bank.change()
    rows = []
    for i, (name, p, lo, hi, bound, expense) in enumerate(targeted(bank)):
        rows.append(simulate(bank, name, delta, p, lo, hi, bound, seed + i, **expense))
    for i, name in enumerate(("bridge", "pairs_fit")):
        plan = plans(cfg)[name]
        pr = service(bank, plan)
        z = pr.value / pr.p[:, None]
        rows.append(
            simulate(
                bank,
                name,
                delta,
                pr.p,
                z,
                z,
                exact_support(plan),
                seed + 12 + i,
                calls=plan.expected_calls,
                labels=pr.resources()["labels"],
                conflict_buys=0,
            )
        )
    for j, (row, z) in enumerate(scenarios):
        p = np.ones(len(z)) / len(z)
        rows.append(
            simulate(
                bank,
                row["policy"],
                delta,
                p,
                z,
                z,
                2,
                seed + 14 + j,
                calls=row["expected_calls"],
                labels=row["review"],
                conflict_buys=0,
            )
        )
    return rows


def witness():
    """Enumerate the clustered null in validation.md without simulation."""
    z = np.r_[np.ones(7), -7.0]
    normal = 0.0
    safe = 0.0
    logpos = 0.0
    logneg = 0.0
    for k in range(8):
        normal += (
            math.comb(7, k) * math.comb(459, 233 - k) / math.comb(467, 233) * (k >= 4)
        )
    for bits in itertools.product(range(2), repeat=8):
        scores = 2 * z * np.array(bits)
        safe += bool(decide(scores, scores, 16)) / 256
        logpos += np.exp(log_factors(scores, 16).sum(axis=1)).mean() / 256
        logneg += np.exp(log_factors(-scores, 16).sum(axis=1)).mean() / 256
    return {
        "inputs": 700,
        "groups": 467,
        "max_size": 8,
        "normal_quota233": normal,
        "mixture_independent_half": safe,
        "expected_e_plus": logpos,
        "expected_e_minus": logneg,
    }
