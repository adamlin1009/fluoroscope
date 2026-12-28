"""Robustness on the observed suite. No fitted scheduler is deployed or validated."""

from itertools import combinations, product

import numpy as np
from scipy.optimize import linprog

from .design import (
    SLOTS,
    WEIGHTS,
    TOTAL,
    A,
    B,
    LATER,
    EARLIER,
    W,
    C,
    E,
    U,
    FIELDS,
    events,
    require,
)
from .estimates import SUITES, WRITER_SETS, PUBLIC, WRITERS, pool, divide, interval

# The same 27 variables are used across every start, input, writer and task.
MARGINS = np.array(
    [
        (SLOTS[:, i] == a) & (SLOTS[:, j] == b)
        for i, j in combinations(range(3), 2)
        for a, b in product(range(3), repeat=2)
    ],
    dtype=float,
)
TARGET = np.full(27, 1 / 9)


def extreme(c):
    res = linprog(c, A_eq=MARGINS, b_eq=TARGET, bounds=(0, None), method="highs")
    require(
        res.success
        and np.allclose(MARGINS @ res.x, TARGET, atol=1e-10, rtol=0)
        and np.min(res.x) >= -1e-10,
        "Infeasible routing program",
    )
    # Check both primal mass and a dual objective certificate.
    dual = res.eqlin.marginals
    require(
        np.max(MARGINS.T @ dual - c) < 1e-10 and abs(res.fun - TARGET @ dual) < 1e-10,
        "Dual does not certify lottery bound",
    )
    return res.fun


def schedule(banks):
    totals = {}
    for (t, w, mode), bank in banks.items():
        if mode:
            continue
        positions = events(bank.grid)[:, :5]
        for k, m in (("split", np.ones(len(positions), bool)), ("complete", bank.good)):
            totals[t, w, k] = (positions[m].sum(0) / bank.trigger.size, m.sum() / bank.trigger.size)
    rows = []
    for scope, wname, k in product(("all", *PUBLIC), WRITER_SETS, ("split", "complete")):
        if scope != "all" and wname != "both":
            continue
        tables = [totals[t, w, k] for t, w in product(SUITES[scope], WRITER_SETS[wname])]
        c = sum(q for q, _ in tables) / sum(m for _, m in tables)
        for j, tag in enumerate(FIELDS):
            a, b, plus, minus = (WEIGHTS[[A, B, LATER, EARLIER]] @ c[j]) / TOTAL
            lo = extreme(c[j])
            hi = -extreme(-c[j])
            require(
                lo <= min(a, b, plus, minus) + 1e-10 and max(a, b, plus, minus) <= hi + 1e-10,
                "Lottery range does not enclose fixed policies",
            )
            rows.append(
                dict(
                    scope=scope,
                    writer=wname,
                    stage=k,
                    metric=tag,
                    A=a,
                    B=b,
                    later=plus,
                    earlier=minus,
                    anonymous_width=abs(a - b),
                    two_slot_width=abs(plus - minus),
                    minimum=lo,
                    maximum=hi,
                    width=hi - lo,
                )
            )
    return rows


def sensitivities(data, draws, links):
    support = []
    flips = []
    for scope, wname in product(("all", *PUBLIC), WRITER_SETS):
        tasks = SUITES[scope]
        writers = WRITER_SETS[wname]
        base = pool(draws, tasks, writers, False)
        den = base["split/n"][0]
        parts = []
        clusters = []
        triggers = []
        for t in tasks:
            arms = {
                k: np.mean([data[t, w, False]["split/" + k] for w in writers], axis=0)
                for k in ("A", "B")
            }
            n = len(links[t])
            parts.append((arms["A"] - arms["B"]) / (n * len(tasks) * den))
            clusters.extend(links[t])
            triggers.append(arms["A"][:, :3].sum(axis=1) > 0)
        raw = np.vstack(parts)
        names, ix = np.unique(clusters, return_inverse=True)
        x = np.zeros((len(names), raw.shape[1]))
        np.add.at(x, ix.reshape(-1), raw)
        fired = np.concatenate(triggers)
        for j, rev in ((W, x[:, U] - x[:, W]), (C, x[:, E])):
            obs = x[:, j]
            tot = obs.sum()
            goal = (base["split/A"][0, j] - base["split/B"][0, j]) / den
            require(np.isclose(tot, goal, atol=1e-11), "Cluster accounting")
            direction = -1 if tot > 0 else 1
            step = rev - obs
            positive = int((obs > 1e-13).sum())
            negative = int((obs < -1e-13).sum())
            # Each linked component is reversed as a whole. Also audit one reference at a time.
            support.append(
                dict(
                    scope=scope,
                    writer=wname,
                    metric=FIELDS[j],
                    inputs=len(raw),
                    sources=len(obs),
                    ever_split=int(fired.sum()),
                    linked_ever_split=len(set(np.array(clusters)[fired])),
                    positive=positive,
                    negative=negative,
                    zero=len(obs) - positive - negative,
                    signed=tot,
                    positive_mass=obs.clip(min=0).sum(),
                    negative_mass=obs.clip(max=0).sum(),
                    max_abs_weighted_change=abs(obs).max(),
                    second_moment_of_weighted_terms=np.mean(obs**2),
                )
            )
            for unit, change in (
                ("component", step),
                ("reference", raw[:, U] - 2 * raw[:, W] if j == W else raw[:, E] - raw[:, C]),
            ):
                # Sharp interval allowing at most k arbitrary binary-reference reversals.
                lower = tot + np.r_[0, np.sort(change.clip(max=0)).cumsum()]
                upper = tot + np.r_[0, np.sort(change.clip(min=0))[::-1].cumsum()]
                edge = lower if direction < 0 else upper

                def reach(v):
                    return int(v[0]) if len(v) else None

                cross = reach(np.flatnonzero(direction * edge >= -1e-13))
                neg = reach(np.flatnonzero(lower <= -0.001 + 1e-13))
                pos = reach(np.flatnonzero(upper >= 0.001 - 1e-13))
                for k in sorted({0, 1, 5, 10, int(np.ceil(0.01 * len(change))), len(change)}):
                    if k <= len(change):
                        flips.append(
                            dict(
                                scope=scope,
                                writer=wname,
                                metric=FIELDS[j],
                                unit=unit,
                                budget=k,
                                minimum=lower[k],
                                maximum=upper[k],
                                first_zero=cross,
                                first_negative_1_per_1000=neg,
                                first_positive_1_per_1000=pos,
                            )
                        )
    return dict(support=support, label_stress=flips)


def residuals(draws):
    """Quantify unobservable case mix and named-writer differences after the primary run."""
    stress = []
    effects = []
    for tag, writers in WRITER_SETS.items():
        v = pool(draws, PUBLIC, writers, False)
        right = divide(v["majority_right/n"], v["split/n"])
        conditional = []
        for nm in ("majority_wrong", "majority_right"):
            conditional.append(divide(v[nm + "/A"][:, W] - v[nm + "/B"][:, W], v[nm + "/n"]))
        a, b = conditional
        observed = divide(v["split/A"][:, W] - v["split/B"][:, W], v["split/n"])
        require(np.allclose(right * b + (1 - right) * a, observed), "Writer strata identity")
        for p in (0.25, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.75):
            stress.append(dict(writer=tag, writer_right=p, **interval(p * b + (1 - p) * a)))
        for key, z in (
            ("right_prevalence", right),
            ("right_minus_wrong", b - a),
            ("balanced", 0.5 * (b + a)),
            ("observed_minus_balanced", (right - 0.5) * (b - a)),
        ):
            effects.append(dict(writer=tag, quantity=key, **interval(z)))
    q, o = [pool(draws, PUBLIC, (w,), False) for w in WRITERS]
    for k, arm in (("A_minus_B", "B"), ("A_minus_blind_random", "blind_random")):
        for j in (C, W, U):
            x, y = (
                divide(u["split/A"][:, j] - u["split/" + arm][:, j], u["split/n"]) for u in (q, o)
            )
            effects.append(
                dict(writer="qwen_minus_olmo", quantity=k + "_" + FIELDS[j], **interval(x - y))
            )
    return dict(case_mix=stress, heterogeneity=effects)
