"""Whole-source inference with exact policy mixtures and a refitted random rate."""

from math import isfinite
import numpy as np
from scipy.stats import beta

from policies import COMPARISONS, FIELDS, IX, NAMES, state

B = 5000
SEED = 271901
EPS = 1.0e-10


def interval(samples):
    a = np.asarray(samples, dtype=float)
    usable = np.isfinite(a[1:])
    ci = (
        np.quantile(a[1:][usable], [0.025, 0.975]) if len(usable) and usable.all() else (None, None)
    )

    def num(x):
        return float(x) if x is not None and isfinite(x) else None

    return dict(mean=num(a[0]), low=num(ci[0]), high=num(ci[1]), defined=int(usable.sum()))


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=np.asarray(b) > EPS)


def weights(groups, links=(), reps=B):
    """Row zero is the unresampled estimate. Components retain original multiplicity."""
    n = len(groups)
    if n != len(set(groups)) or not n:
        raise ValueError("One paired record per source required")
    root = {key: key for key in groups}

    def find(x):
        while root[x] != x:
            x = root[x]
        return x

    for edge in links:
        left, right = edge["left"], edge["right"]
        if left in root and right in root:
            root[find(left)] = find(right)
    labels = [find(x) for x in groups]
    mapping = {v: i for i, v in enumerate(dict.fromkeys(labels))}
    q = len(mapping)
    counts = np.random.default_rng(SEED).multinomial(q, np.full(q, 1.0 / q), size=reps)
    out = np.empty((reps + 1, n), dtype=float)
    out[0] = 1 / n
    out[1:] = counts[:, [mapping[x] for x in labels]]
    out[1:] /= out[1:].sum(axis=1)[:, None]
    return out, q


def draws(w, valid, disputed, arrays):
    """All paired outcomes use the same weights. Never bootstrap individual assignments."""
    mean = {k: w @ a for k, a in arrays.items() if k != "random"}
    q = w @ valid.astype(float)
    rate = np.divide(w @ disputed.astype(float), q, out=np.zeros_like(q), where=q > 0)
    review = mean["distributed"]
    writer = mean["writer"]
    mean["random"] = writer + rate[:, None] * (review - writer)
    np.testing.assert_allclose(
        mean["adaptive"][:, IX["nominal"]], mean["random"][:, IX["nominal"]], atol=EPS
    )
    return mean, rate


def effect_assessment(ci, margin=0):
    if ci["defined"] != B or ci["low"] is None or ci["high"] is None:
        return "unavailable"
    if ci["low"] > margin + EPS:
        return "above"
    if ci["high"] < margin - EPS:
        return "below"
    return "inconclusive"


def frontier(means, field):
    return [
        k
        for k in NAMES
        if not any(
            means[j][0, IX[field]] <= means[k][0, IX[field]] + EPS
            and means[j][0, 0] >= means[k][0, 0] - EPS
            and (
                means[j][0, IX[field]] < means[k][0, IX[field]] - EPS
                or means[j][0, 0] > means[k][0, 0] + EPS
            )
            for j in NAMES
            if j != k
        )
    ]


def policy_totals(means, y_rate):
    records = {}
    for name, mat in means.items():
        rates = {k: interval(mat[:, j]) for j, k in enumerate(FIELDS)}
        cov = mat[:, 0] + mat[:, 1]
        rates.update(coverage=interval(cov), conditional=interval(ratio(mat[:, 0], cov)))
        if name not in ("gemma", "pooled", "copy"):
            rates.update(
                negative_approval=interval(ratio(mat[:, 3], 1 - y_rate)),
                positive_approval=interval(ratio(mat[:, 4], y_rate)),
                review_unless_unanimous_yes=interval(1 - mat[:, 3] - mat[:, 4]),
            )
        else:
            rates.pop("yes_error")
            rates.pop("yes_valid")
        records[name] = rates
    return records


def differences(a, b):
    contrast = a - b
    out = {
        k: interval(contrast[:, IX[k]])
        for k in ("correct", "incorrect", "defer", "calls", "retries", "tokens", "seconds")
    }
    out["coverage"] = interval(-contrast[:, IX["defer"]])
    out["conditional"] = interval(
        ratio(a[:, 0], a[:, 0] + a[:, 1]) - ratio(b[:, 0], b[:, 0] + b[:, 1])
    )
    for key in ("calls", "tokens", "seconds"):
        out[key + "_saved_fraction"] = interval(1 - ratio(a[:, IX[key]], b[:, IX[key]]))
    cost = contrast[:, IX["calls"]]
    sign = float(np.sign(cost[0])) if abs(cost[0]) > EPS else 0
    out["more_expensive"] = "adaptive" if sign > 0 else ("comparator" if sign < 0 else "tie")
    out["per_1000_extra_calls"] = interval(ratio(1000 * sign * contrast[:, 0], sign * cost))
    return out


def switching(w, arrays, mask):
    """Separate wrong answers from abstentions and keep losses on correct writers."""
    d = arrays["distributed"]
    writer = arrays["writer"][:, 0]
    weight = w @ mask.astype(float)
    segments = {
        "writer_error": 1 - writer,
        "rescued": (1 - writer) * d[:, 0],
        "spoiled": writer * d[:, 1],
        "lost_to_deferral": writer * d[:, 2],
        "error_to_deferral": (1 - writer) * d[:, 2],
        "net": d[:, 0] - writer,
    }
    result = {"n": int(mask.sum()), "frequency": interval(weight)}
    np.testing.assert_allclose(
        segments["net"][mask],
        (segments["rescued"] - segments["spoiled"] - segments["lost_to_deferral"])[mask],
        atol=EPS,
    )
    for name, case in segments.items():
        amount = w @ (mask * case)
        result[name] = dict(all=interval(amount), among=interval(ratio(amount, weight)))
    return result


def worst_unanswered(arrays, valid, dispute):
    """Outer ranges from arbitrary correctness on deferred mass with common branches shared."""
    r = float(dispute.sum() / max(1, valid.sum()))
    a = arrays["adaptive"]
    f = arrays["distributed"][:, 2]
    out = {}
    for name in COMPARISONS:
        other = arrays[name]
        delta = a[:, 0] - other[:, 0]
        minus, plus = other[:, 2], a[:, 2]
        if name in ("writer", "distributed", "random"):
            review_rate = {"writer": 0, "distributed": 1, "random": r}[name]
            weight = valid * (dispute.astype(float) - review_rate)
            minus = np.maximum(-weight, 0) * f
            plus = np.maximum(weight, 0) * f
        out[name] = [float((delta - minus).mean()), float((delta + plus).mean())]
    return out


def operational(rows, arrays, links=(), reps=B):
    valid, dispute = state(rows)
    w, nclusters = weights([r["group"] for r in rows], links, reps)
    mu, rate = draws(w, valid, dispute, arrays)
    for name in arrays:
        np.testing.assert_allclose(mu[name][0], arrays[name].mean(axis=0), atol=EPS)
    panels = policy_totals(mu, w @ np.array([r["label"] for r in rows], float))
    contrasts = {name: differences(mu["adaptive"], mu[name]) for name in COMPARISONS}
    gates = {
        k: switching(w, arrays, mask)
        for k, mask in (("unanimous", valid & ~dispute), ("disputed", dispute))
    }
    d = arrays["distributed"] - arrays["writer"]
    on = w @ (dispute[:, None] * d)
    off = w @ ((valid & ~dispute)[:, None] * d)
    # Verify all correctness identities for every resample. Other arms can have
    # different work on invalid cases, which do not contribute correct mass.
    for name, expected in (
        ("writer", on),
        ("distributed", -off),
        ("random", (1 - rate[:, None]) * on - rate[:, None] * off),
    ):
        np.testing.assert_allclose((mu["adaptive"] - mu[name])[:, 0], expected[:, 0], atol=EPS)
    harms = int(np.sum(arrays["adaptive"][:, 0] < arrays["distributed"][:, 0] - EPS))
    n = len(rows)
    floor = -float(beta.ppf(0.975, harms + 1, n - harms)) if harms < n else -1.0
    core = dict(
        n=n,
        components=nclusters,
        replicates=reps,
        seed=SEED,
        valid=int(valid.sum()),
        disputed=int(dispute.sum()),
        rate=interval(rate),
        conditional_trigger=interval(ratio(w @ dispute.astype(float), w @ valid.astype(float))),
        constant_difference={
            k: bool(np.ptp(arrays["adaptive"][:, 0] - arrays[k][:, 0]) <= EPS)
            for k in ("distributed", "writer")
        },
        totals=panels,
        comparisons=contrasts,
        strata=gates,
        adaptive_vs_writer=effect_assessment(contrasts["writer"]["correct"]),
        adaptive_vs_random=effect_assessment(contrasts["random"]["correct"]),
        adaptive_vs_distributed_margin=effect_assessment(
            contrasts["distributed"]["correct"], -0.005
        ),
        width_from_unanswered=worst_unanswered(arrays, valid, dispute),
        frontier={k: frontier(mu, k) for k in ("calls", "tokens")},
    )
    if not links:
        core.update(harm_cases=harms, independent_harm_floor=floor)
    return core
