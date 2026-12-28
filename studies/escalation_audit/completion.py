"""Exploratory handoff-only completion. No callable scorer can read a hidden label."""

from collections.abc import Callable
from itertools import combinations

import numpy as np

from .feedback import NEW, OLD


def complement(pair):
    return tuple(i for i in range(6) if i not in pair)


PARTITIONS = tuple((i, j, k) for i, j in combinations(OLD, 2) for k in NEW)
FIXED = (0, 1, 5)


def is_release(values):
    return values[0] >= 0 and all(a == values[0] for a in values[1:])


def finish(candidates, unseen, query):
    """Can an endpoint still issue one of these wrong automatic answers?"""
    if not candidates:
        return 0
    for j in sorted(unseen):
        v = query(j)
        if v not in candidates:
            return 0
        candidates = {v}
    return 1


def partial(view, who, label, ask, new):
    """A shared voter rules out conflict. Only the other endpoint could be wrong."""
    shared = sorted(set(OLD) & set(new))
    if not shared:
        raise ValueError("no common role")
    other = new if who == OLD else OLD
    fragment = [view[i] for i in shared]
    if not is_release(fragment) or fragment[0] == label:
        return 0
    return (1 if who == OLD else -1) * finish({fragment[0]}, set(other) - set(who), ask)


def signed_observation(
    who: tuple,
    visible: tuple,
    label: int,
    query: Callable[[int], int],
    *,
    mixed=FIXED,
    new=NEW,
):
    """Return −1, 0, +1. There is no label and no callback on a valid release.

    For shared endpoints only the endpoint coin is used. With four live arms
    the two complementary mixed halves must be fixed before observing votes.
    """
    if len(who) != len(visible) or len(set(who)) != len(who) or min(visible) < -1:
        raise ValueError("bad live response")
    if new == NEW:
        if mixed not in PARTITIONS or who not in (OLD, NEW, mixed, complement(mixed)):
            raise ValueError("unknown partition")
    elif (
        who not in (OLD, new)
        or len(new) != 3
        or len(set(new)) != 3
        or not set(OLD) & set(new)
    ):
        raise ValueError("invalid common-role panel")
    if is_release(visible):
        if label != -1:
            raise ValueError("release label leak")
        return 0
    if label < 0:
        raise ValueError("missing handoff label")
    view = dict(zip(who, visible, strict=True))
    if new != NEW:
        return partial(view, who, label, query, new)
    if who in (OLD, NEW):
        # The alternative could release wrong only if all its unobserved votes
        # agree on z. For that z some mixed half must also release.
        values = set()
        for half in (mixed, complement(mixed)):
            part = [view[j] for j in half if j in view]
            if is_release(part) and part[0] != label:
                values.add(part[0])
        return (1 if who == OLD else -1) * finish(values, complement(who), query)

    d = 0
    for endpoint, sign in ((OLD, -1), (NEW, 1)):
        part = [view[j] for j in endpoint if j in view]
        if is_release(part) and part[0] != label:
            d += sign * finish({part[0]}, set(endpoint) - set(who), query)
    return d


def logged(bank, who, *, mixed=FIXED, new=NEW):
    """Simulator. Meter every request. A callback is forbidden on an automatic row."""
    s = bank.emit(who)
    scores = np.zeros(bank.n, np.int8)
    calls = np.zeros(bank.n, np.int8)
    for i in np.flatnonzero(s.handoff):
        queried = set(who)

        def ask(j, i=i, queried=queried):
            if j in queried or s.label[i] < 0:
                raise ValueError("duplicated or unauthorized role")
            calls[i] += 1
            queried.add(j)
            return int(bank.votes[i, j])

        scores[i] = signed_observation(
            who, tuple(s.votes[i]), int(s.label[i]), ask, mixed=mixed, new=new
        )
    return scores, calls


def check_completion(bank, *, shared=False, random=True):
    """Enumerate rather than run any models. Only the simulator checks oracle signs."""
    new = bank.shared_new if shared else NEW
    d = bank.change(new)
    configs = (FIXED,) if shared or not random else PARTITIONS
    values = []
    used = []
    harm = []
    hand = []
    roles = []
    for mixed in configs:
        arms = (OLD, new) if shared else (OLD, NEW, mixed, complement(mixed))
        z = []
        for who in arms:
            v, c = logged(bank, who, mixed=mixed, new=new)
            z.append(v)
            used.append(c.copy())
            hand.append(bank.actions(who) < 0)
            harm.append(bank.wrong(who))
            roles.append(who)
        # Every latent state, not just an average identity.
        if not np.all(np.array(z).sum(axis=0) == d * len(arms) / 2) or not np.all(
            np.abs(z).sum(axis=0) == abs(d) * len(arms) / 2
        ):
            raise ArithmeticError("wrong ternary distribution")
        values.extend(z)
    return np.array(values) * 2, np.array(used), np.array(hand), np.array(harm), roles


def exact_cost(bank, shared=False, random=True):
    z, c, h, u, arms = check_completion(bank, shared=shared, random=random)
    n = len(z)
    name = "common_finish" if shared else ("four_random" if random else "four_fixed")
    a = profile(bank, name, 0.0 if shared else 0.5, arms, np.ones(n) / n, z, c, h, u)
    return a, z


def arm_list(alpha, short=False, fixed=False):
    if not 0 < alpha <= 1:
        raise ValueError("positive mixture needed")
    b = () if alpha == 1 else (OLD, NEW)
    if short:
        mix = tuple((i, j) for i in OLD for j in NEW)
    elif fixed:
        mix = (FIXED, complement(FIXED))
    else:
        mix = tuple(live for k in PARTITIONS for live in (k, complement(k)))
    p = np.array([(1 - alpha) / 2] * len(b) + [alpha / len(mix)] * len(mix))
    return b + mix, p


def score_after_handoff(arms, p, observed, label, control=None):
    """Inside the completed log only: H=1 was already enforced by the service."""
    from .feedback import release

    if observed.shape != (len(label), 6) or np.any(label < 0):
        raise ValueError("completed handoffs required")
    h = np.stack([release(observed[:, a]) < 0 for a in arms])
    q = p @ h
    if np.any(q <= 0):
        raise ValueError("unobservable completion")
    a, b = (release(observed[:, r]) for r in (OLD, NEW))
    d = ((b != label) & (b >= 0)).astype(int) - ((a != label) & (a >= 0))
    if control is None:
        return d / q
    # Conditional expectation over the unseen release assignments.
    return (d - (p * control) @ (~h)) / q


def profile(bank, name, alpha, arms, p, z, c, h, u, *, residual=0.0):
    """Moments for iid lotteries at the group level. No inference from simulations."""
    new = bank.shared_new if name == "common_finish" else NEW
    d = bank.change(new)
    if not np.allclose(p @ z, d, rtol=0, atol=1e-10):
        raise ArithmeticError("completion bias")
    v = bank.scaled(z.T).T
    delta = bank.scaled(d)
    cond = (p @ np.sum((v - delta) ** 2, axis=1)) / bank.g**2
    # If a secondary lottery is independent for each input, its expected
    # per-input residual variance adds residual / n to the group estimator.
    cond += residual / bank.n
    coef = float(p @ (z * z).mean(axis=1) - d.mean() ** 2 + residual)
    calls = float(p @ np.array([len(r) for r in arms]))
    more = float(p @ c.mean(axis=1))
    reviews = float(p @ h.mean(axis=1))
    wrong = float(p @ u.mean(axis=1))
    delta_w = wrong - (bank.wrong(OLD).mean() + bank.wrong(new).mean()) / 2
    six = np.array([x + len(a) for a, x in zip(arms, c, strict=True)]) == 6
    return {
        "policy": name,
        "mixed_mass": alpha,
        "delta": float(d.mean()),
        "iid_coefficient": coef,
        "assignment_sd": np.sqrt(cond),
        "fresh_se": np.sqrt(cond + bank.scaled(d - d.mean()).var(ddof=1) / bank.g),
        "review": reviews,
        "wrong": wrong,
        "extra_wrong": delta_w,
        "live_calls": calls,
        "extra_calls": more,
        "expected_calls": calls + more,
        "rate_six": float(p @ six.mean(axis=1)),
        "calls_product": coef * (calls + more),
        "cost_product": coef * (0.01 * (calls + more) + reviews),
        "known_nonzero": float(abs(d).mean()),
        "price": 0.01 * (calls + more) + reviews,
    }


def post(bank, alpha, short=False, fixed=False):
    """The short option is an out-of-regime unit check. It needs four deferred calls."""
    arms, p = arm_list(alpha, short, fixed)
    z = []
    c = []
    h = []
    w = []
    for a in arms:
        s = bank.emit(a)
        who = s.handoff
        v = np.zeros(bank.n)
        v[who] = score_after_handoff(arms, p, bank.votes[who], s.label[who])
        z.append(v)
        h.append(who)
        w.append(bank.wrong(a))
        c.append((6 - len(a)) * who)
    k = "post_link" if short else ("post_fixed" if fixed else "post")
    return profile(bank, k, alpha, arms, p, *map(np.array, (z, c, h, w)))


def exposure_bound(alpha):
    """Worst n × variance of a universally unbiased comparison under mixed quota."""
    if not 0 < alpha <= 1:
        raise ValueError("positive mixed mass required")
    a = min(0.75, alpha)
    p = 1 - a
    if a <= 1 / 3:
        v = 0.25
        x = 0.0
    else:
        v = 1 - 1.5 * np.sqrt(p / (3 - a))
        x = (v - 0.25) / (2 * v - v * v - 0.25)
    return {
        "exposure": alpha,
        "alpha": a,
        "x": x,
        "v": v,
        "F": 0.5 - v,
        "G": 1.0,
        "coefficient": 1 / a + 4 * x * x / (3 - a),
        "thinning": min(0.5, alpha),
    }


def controls(bank, cap=1.0):
    """Complete all six roles on handoff. Release controls use only assigned arm."""
    from .reviews.completion_referee import certificate

    alpha, a, b, _, _ = certificate(cap)
    arms, p = arm_list(alpha)
    adjustments = np.array(
        [
            (1 if sum(j >= 3 for j in arm) >= 2 else -1)
            * (a if arm in (OLD, NEW) else b)
            for arm in arms
        ]
    )
    z = []
    h = []
    w = []
    for arm, c in zip(arms, adjustments, strict=True):
        s = bank.emit(arm)
        mask = s.handoff
        x = np.full(bank.n, c, dtype=float)
        x[mask] = score_after_handoff(
            arms, p, bank.votes[mask], s.label[mask], adjustments
        )
        z.append(x)
        h.append(mask)
        w.append(bank.wrong(arm))
    return profile(
        bank,
        "post_controls",
        alpha,
        arms,
        p,
        np.array(z),
        3 * np.array(h),
        np.array(h),
        np.array(w),
    )


def compare_four(bank):
    """One further vote per handoff. Secondary draw is per question, live arm per group."""
    from .reviews import completion_referee as referee

    weights = referee.four_assignment()
    arms = tuple(weights)
    p = np.array(tuple(weights.values()))
    z = []
    h = []
    w = []
    resid = []

    for arm in arms:
        s = bank.emit(arm)
        mask = s.handoff
        m1 = np.empty(bank.n)
        var = np.zeros(bank.n)
        for i, live in enumerate(s.votes):
            choices = referee.four_choices(arm, live)
            if not choices:
                if mask[i]:
                    raise ValueError("missing shadow")
                m1[i] = referee.four_score(arm, live)
                continue
            if not mask[i]:
                raise ValueError("unexpected request")
            probs = np.array(list(choices.values()), float)
            x = np.array(
                [
                    referee.four_score(
                        arm,
                        live,
                        shadow_role=k,
                        shadow_vote=bank.votes[i, k],
                        truth=s.label[i],
                    )
                    for k in choices
                ]
            )
            m1[i] = probs @ x
            var[i] = probs @ (x - m1[i]) ** 2
        z.append(m1)
        resid.append(var.mean())
        h.append(mask)
        w.append(bank.wrong(arm))
    return profile(
        bank,
        "fourth_vote",
        referee.M_STAR,
        arms,
        p,
        np.array(z),
        np.array(h, dtype=int),
        np.array(h),
        np.array(w),
        residual=float(p @ resid),
    )
