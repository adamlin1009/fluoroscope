"""Disjoint triples in the archived six-slot banks. A different target from rereading fixed drafts."""

import numpy as np

from studies.draft_visibility.retrospective import averages
from .design import C, E, W, STARTS, TOTAL, require
from .replay import within_verdict
from .estimates import PUBLIC, WRITERS, WRITER_SETS, SEED, REPS, divide, interval

METRICS = ("yes", "unsafe", "cycle_yes", "copy_yes", "copy_unsafe", "alignment_unsafe")
TERMS = ("double_split", "mean", "same", "disjoint", "both_nonzero", "opposing", "both_positive")
TARGETS = ("natural", "both_depart")


def partition(d, eligible):
    """Per writer-question. Twenty ordered complements give ten unordered partitions."""
    n = len(d)
    require(d.shape[:2] == (n, 20) == eligible.shape, "Bad partition arrays")
    require(np.all(np.sort(np.c_[STARTS, STARTS[::-1]]) == np.arange(6)), "Shared slots")
    pair = eligible & eligible[:, ::-1]
    a = d * pair[..., None]
    b = a[:, ::-1, :]
    z = np.stack(
        [
            np.broadcast_to(pair[..., None], a.shape),
            a,
            a * a,
            a * b,
            a * b != 0,
            a * b < 0,
            (a > 0) & (b > 0),
        ],
        axis=-1,
    )
    require(
        np.allclose((z[..., 2] - z[..., 3]).mean(1), ((a - b) ** 2).mean(1) / 2),
        "Disjoint identity",
    )
    return z.mean(axis=1)


def moments(b):
    y = b.label[b.source]
    sign = np.where(b.right, 1, -1)
    # Literal copies give 2/9 more YES majority when the dominant draft verdict is YES.
    values = (
        np.stack(
            [
                np.where(y, b.gap[:, C], b.gap[:, E]),
                b.gap[:, W],
                np.where(y, b.cycle[:, C], b.cycle[:, E]),
                np.where(y, 12 * sign, -12 * sign),
                6 * sign,
                b.gap[:, W] - within_verdict(b)[:, W],
            ],
            axis=1,
        )
        / TOTAL
    )
    x = np.zeros((*b.trigger.shape, len(METRICS)))
    x[b.trigger] = values
    depart = b.trigger.copy()
    depart[b.trigger] = np.any(b.grid != b.votes[:, None, :], axis=(1, 2))
    return np.stack([partition(x, b.trigger), partition(x, depart)], axis=1)


def analyze(banks, links, reps=REPS):
    rng = np.random.default_rng(SEED)
    draws, support, contributions = {}, {}, {}
    for task in sorted(PUBLIC):
        a = np.stack([moments(banks[task, w, False]) for w in WRITERS], axis=1)
        contributions[task] = a.mean(axis=1)[..., [0, 3]]
        z = averages(a.reshape(len(a), -1), links[task], rng, reps)
        draws[task] = z.reshape(reps + 1, *a.shape[1:])
        support[task] = np.rint(a[..., 0, 0] * 10).astype(int)
    rows = []
    raw = []
    for scope in ("all", *PUBLIC):
        ts = PUBLIC if scope == "all" else [scope]
        for tag, writers in WRITER_SETS.items():
            ix = [WRITERS.index(w) for w in writers]
            x = np.mean([draws[t][:, ix] for t in ts], axis=(0, 2))
            for k, subgroup in enumerate(TARGETS):
                mask = [support[t][:, ix, k] for t in ts]
                raw.append(
                    dict(
                        scope=scope,
                        writer=tag,
                        subset=subgroup,
                        inputs=sum(len(a) for a in mask),
                        banks=sum(a.size for a in mask),
                        eligible_banks=sum(np.count_nonzero(a) for a in mask),
                        eligible_inputs=sum(np.count_nonzero(a.any(1)) for a in mask),
                        eligible_sources=sum(
                            len(set(links[t][v.any(1)])) for t, v in zip(ts, mask, strict=True)
                        ),
                        partitions=sum(a.sum() for a in mask),
                    )
                )
                for i, metric in enumerate(METRICS):
                    m = x[:, k, i]
                    q = m[:, 0]
                    rates = {name: divide(m[:, j], q) for j, name in enumerate(TERMS) if j}
                    rates["centered"] = rates["disjoint"] - rates["mean"] ** 2
                    rates["one_half_difference_sq"] = rates["same"] - rates["disjoint"]
                    rates["all_screens_product"] = m[:, 3]
                    rates["double_split"] = q
                    for name, vals in rates.items():
                        rows.append(
                            dict(
                                scope=scope,
                                writer=tag,
                                subset=subgroup,
                                metric=metric,
                                term=name,
                                **interval(vals),
                            )
                        )
    return dict(
        disjoint=rows,
        disjoint_support=raw,
        disjoint_stability=influence(contributions, links, draws),
    )


def influence(contributions, links, draws):
    """Post-hoc fragility of the twelve pooled products. Exact leave-one-component-out endpoints."""
    total = np.mean([x.mean(axis=0) for x in contributions.values()], axis=0)
    all_draws = np.mean(list(draws.values()), axis=(0, 2))
    x = divide(all_draws[..., 3], all_draws[..., 0])
    require(np.isfinite(x).all(), "Missing pooled complement product")
    sd = x[1:].std(0, ddof=1)
    require((sd > 0).all(), "Empty product variation")
    multiplier = np.quantile(np.max(abs(x[1:] - x[0]) / sd, axis=(1, 2)), 0.95)
    leave = []
    signs = []
    for t, term in contributions.items():
        _, ix, num = np.unique(links[t], return_inverse=True, return_counts=True)
        h = np.zeros((len(num), *term.shape[1:]))
        np.add.at(h, ix.reshape(-1), term)
        signs.append(np.sign(np.round(h[..., 1], 14)))
        outside = (term.sum(0) - h) / (len(term) - num[:, None, None, None])
        reduced = total + (outside - term.mean(0)) / len(contributions)
        leave.append(divide(reduced[..., 1], reduced[..., 0]))
    leave = np.concatenate(leave)
    require(np.isfinite(leave).all(), "No leave-one-out support")
    signs = np.concatenate(signs)
    require(
        np.allclose(x[0], total[..., 1] / total[..., 0], atol=1e-13, rtol=0), "Complement pooling"
    )
    rows = []
    for k, subset in enumerate(TARGETS):
        for j, metric in enumerate(METRICS):
            radius = multiplier * sd[k, j]
            estimate = x[0, k, j]
            frac = divide(x[:, k, j], divide(all_draws[:, k, j, 2], all_draws[:, k, j, 0]))
            rows.append(
                dict(
                    subset=subset,
                    metric=metric,
                    positive=(signs[:, k, j] > 0).sum(),
                    negative=(signs[:, k, j] < 0).sum(),
                    estimate=estimate,
                    delete_min=leave[:, k, j].min(),
                    delete_max=leave[:, k, j].max(),
                    multiplier=multiplier,
                    simultaneous_low=estimate - radius,
                    simultaneous_high=estimate + radius,
                    **{"product_over_square_" + key: v for key, v in interval(frac).items()},
                )
            )
    return rows
