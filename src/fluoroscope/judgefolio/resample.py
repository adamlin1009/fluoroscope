"""Paired, fixed-source sensitivity to sampling clusters, including the maximum."""

import numpy as np

from .policies import RULES, choose, inputs, majority_credit, portfolio
from .settings import DRAWS, MAX_ATTEMPTS, PREFIX_SEED, PRIMARY, REFIT_SEED, REFITS
from .study import BUDGETS, JUDGES, splits, target

METRICS = (*RULES, "h", "h_fixed")
JOINT = ("v", "s", "h", "h_fixed")


def multiplicity(clusters, parts, total, seed, joint):
    """Draw once per task and replicate. Reject infeasible draws as a whole."""
    _, group = np.unique(clusters, return_inverse=True)
    n = group.max() + 1
    rng = np.random.default_rng(seed)
    slots = np.column_stack([np.bincount(group[s.ev], minlength=n) for s in parts])
    freq = np.bincount(group)
    keep = []
    remaining = total
    for _ in range(MAX_ATTEMPTS):
        counts = rng.multinomial(n, np.full(n, 1 / n), size=remaining)
        ev = counts @ slots
        ok = (ev > 0).all(1)
        if joint:
            ok &= ((counts @ freq)[:, None] - ev >= PRIMARY).all(1)
        keep.append(counts[ok].astype(np.int16))
        remaining -= int(ok.sum())
        if remaining == 0:
            return (
                group,
                np.concatenate(keep),
                sum(len(k) * (i + 1) for i, k in enumerate(keep)) - total,
            )
    raise ValueError("Too few feasible whole draws")


def fixed_split(correct, credit, weights):
    """Scores with fitted policies frozen, reselecting the best member per draw."""
    k, p = credit.shape[1:]
    norm = weights / weights.sum(1, keepdims=True)
    members = norm @ correct
    best = members.max(1)
    old = members[:, correct.sum(0).argmax()]
    scores = (norm @ credit.reshape(len(correct), -1)).reshape(len(weights), k, p)
    return np.concatenate(
        [
            scores,
            np.broadcast_to(
                np.stack([best, old], axis=-1)[:, None, :], (len(norm), k, 2)
            ),
        ],
        axis=-1,
    )


def fixed(plan, root, dest, api):
    task = target(root, api, plan.row)
    parts = list(splits(task, plan, api))
    path = dest / task.name
    b = DRAWS[task.split]
    group, count, rejected = multiplicity(
        task.cluster, parts, b, [PREFIX_SEED, plan.seeds["split"]], False
    )
    result = np.zeros((b, len(BUDGETS), len(METRICS)))
    with np.load(path / "calculations.npz", allow_pickle=False) as original:
        for s in parts:
            if not np.array_equal(original[f"ev_{s.index}"], s.ev):
                raise ValueError("Assessment rows changed")
            correct = original[f"correct_{s.index}"]
            cred = original[f"credits_{s.index}"]
            for i in range(0, b, 256):
                selected = slice(i, i + 256)
                freq = count[selected][:, group[s.ev]].astype(float)
                result[selected] += fixed_split(correct, cred, freq) / len(parts)
    if np.any(result[:, :, METRICS.index("h")] < result[:, :, -1] - 1e-12):
        raise ValueError("Winner not recomputed")
    np.savez_compressed(
        path / "fixed.npz",
        mean=result,
        rejected=rejected,
        count=count,
        metrics=METRICS,
        budgets=BUDGETS,
    )
    return b


def audit_prefix(ordered, weights, k=PRIMARY):
    """Preserve the ordering of ties. Repeated cases are repeated sampling slots."""
    last = np.searchsorted(weights.cumsum(), k)
    if last >= len(ordered):
        raise ValueError("Short bootstrap audit")
    return np.repeat(ordered[: last + 1], weights[: last + 1])[:k]


def refit(plan, root, dest, api):
    task = target(root, api, plan.row)
    parts = list(splits(task, plan, api))
    path = dest / task.name
    b = REFITS[task.split]
    group, count, rejected = multiplicity(
        task.cluster, parts, b, [REFIT_SEED, plan.seeds["split"]], True
    )
    result = np.empty((b, len(parts), len(JOINT)))
    w = np.empty((b, len(parts), JUDGES))
    select = np.empty((b, len(parts)), np.int8)
    flags = np.empty((b, len(parts)), dtype="U6")
    unique = np.empty((b, len(parts)), np.int16)
    for s in parts:
        j = s.index
        votes, y = task.V[s.ev], task.y[s.ev]
        correct = votes == y[:, None]
        ev = count[:, group[s.ev]]
        norm = ev / ev.sum(1, keepdims=True)
        member = norm @ correct
        result[:, j, 2] = member.max(1)
        result[:, j, 3] = member[:, correct.sum(0).argmax()]
        order = group[s.audit]
        for i, counts in enumerate(count):
            ix = audit_prefix(s.audit, counts[order])
            unique[i, j] = len(np.unique(ix))
            x, m = inputs(task.V[ix], task.y[ix])
            a, mu, flag = portfolio(x, m, plan.prior, plan.nu, api)
            single = choose(mu, s.keys[PRIMARY])
            w[i, j], select[i, j], flags[i, j] = a, single, flag
            result[i, j, 0] = norm[i] @ majority_credit(votes, y, a)
            result[i, j, 1] = member[i, single]
    if (
        not np.isfinite(result).all()
        or (result[:, :, 2] + 1e-12 < result[:, :, 1]).any()
    ):
        raise ValueError("Invalid joint resample")
    np.savez_compressed(
        path / "refit.npz",
        count=count,
        rejected=rejected,
        metrics=JOINT,
        score=result,
        weights=w,
        selected=select,
        flags=flags,
        unique=unique,
    )
    return b
