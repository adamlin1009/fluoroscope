"""Public point estimates. All transitions below use the full indicated denominator."""

import numpy as np

from .bank import COLUMNS, USD
from .ranking import Rank
from .schema import RATES, RAW

COSTS = ("calls", "tokens", "usd", "latency")


def ratio(x, y):
    return float(x / y) if y > 0 else None


def outcomes(mass, work):
    correct, wrong, defer = mass
    report = dict(zip(COLUMNS, map(float, work), strict=True))
    report.update(
        correct=float(correct),
        wrong=float(wrong),
        defer=float(defer),
        coverage=float(correct + wrong),
        accuracy=ratio(correct, correct + wrong),
        tokens=report["input"] + report["output"],
        cache_fraction=ratio(report["cached"], report["input"]),
        retries=report["calls"] - report["nominal"],
        per_1000=dict(zip(("correct", "wrong", "defer"), (mass * 1000).tolist(), strict=True)),
    )
    return report


def point(bank, mask, p, name, arm):
    """p is unconditional on the subset, zero outside valid masked inputs."""
    n = int(mask.sum())
    q = p / n
    base = mask / n
    cost = base @ bank.base.work + q @ arm.work
    if name in bank.pred:
        cost += (bank.valid * base) @ bank.feature
    result = outcomes((base - q) @ bank.base.mass + q @ arm.mass, cost)
    result["reviewed"] = float(q.sum())
    result["unanimous_reviewed"] = float(q @ bank.unanimous)
    for k, v in bank.events(arm).items():
        result[k] = float(q @ v)
        result["unanimous_" + k] = float((q * bank.unanimous) @ v)
    result.update(
        net_per_review=ratio(result["net"], result["reviewed"]),
        corrections_per_review=ratio(result["corrected"], result["reviewed"]),
        efficiency_per_1000_extra_calls=ratio(1000 * result["net"], q @ arm.work[:, 0]),
        net_per_usd=ratio(result["net"], result["usd"] - base @ bank.base.work[:, USD]),
        recall_errors=ratio(result["detected"], base @ bank.base.mass[:, 1]),
        recall_unanimous_errors=ratio(
            result["unanimous_detected"], (base * bank.unanimous) @ bank.base.mass[:, 1]
        ),
    )
    return result


def align(cost, gain, span):
    """Interpolate a *mixture of policies* at a common ex-post mean cost.

    Rows index paired bootstrap draws. Inputs are increments over never. The
    reference span is the incremental cost of always using natural review.
    Return gains at target costs and normalized area on the full common span.
    """
    c = np.column_stack((np.zeros(len(cost)), cost))
    g = np.column_stack((np.zeros(len(gain)), gain))
    dx = np.diff(c, axis=1)
    if (dx < -1e-12).any():
        raise ValueError("Nonmonotone policy costs")
    targets = span[:, None] * np.array(RATES) / 100
    row = np.arange(len(cost))[:, None]
    hi = np.ones_like(targets, dtype=int)
    for k in range(1, len(RATES)):
        hi += c[:, k : k + 1] < targets
    lo = hi - 1
    left = c[row, lo]
    width = c[row, hi] - left
    ratio = np.divide(targets - left, width, where=width > 0, out=np.zeros_like(targets))
    y = g[row, lo] + np.clip(ratio, 0, 1) * (g[row, hi] - g[row, lo])
    # Never extrapolate or infer a curve through an unpriced intervention.
    reachable = (span[:, None] > 0) & (targets <= c[:, -1:] * (1 + 1e-12))
    y[~reachable] = np.nan
    defined = np.all((dx > 0) | (np.abs(np.diff(g, axis=1)) < 1e-12), axis=1)
    y[~defined] = np.nan
    right = np.minimum(c[:, 1:], span[:, None])
    weight = np.maximum(0, right - c[:, :-1])
    alpha = np.divide(weight, dx, out=np.zeros_like(weight), where=dx > 0)
    area = np.sum(weight * (g[:, :-1] + 0.5 * alpha * np.diff(g, axis=1)), axis=1)
    return y, np.divide(area, span, out=np.full(len(cost), np.nan), where=np.isfinite(y[:, -1]))


def cost_table(curve, never, always):
    metrics = {}
    gain = np.array([[curve[str(b)]["net"] for b in RATES]])
    for k in COSTS:
        cost = np.array([[curve[str(b)][k] - never[k] for b in RATES]])
        span = always[k] - never[k]
        y, area = align(cost, gain, np.array([span]))
        metrics[k] = {
            "span": span,
            "net": {
                str(b): float(z) if np.isfinite(z) else None
                for b, z in zip(RATES, y[0], strict=True)
            },
            "mean_correct": float(never["correct"] + area[0]) if np.isfinite(area[0]) else None,
            "area_correct": float(span * (never["correct"] + area[0]))
            if np.isfinite(area[0])
            else None,
        }
    return metrics


def calibration(bank):
    x = bank.valid
    if not x.any():
        return {}
    ev = bank.events(bank.review)
    targets = {
        "risk": bank.base.mass[:, 1],
        "value": ev["net"],
        "correction": ev["corrected"],
        "harm": ev["spoiled"],
        "lost": ev["lost"],
        "wrong": ev["panel_wrong"],
        "defer": ev["panel_defer"],
        "component_value": ev["net"],
        "srr_adjusted": ev["net"],
    }
    out = {}
    for name, scores in bank.pred.items():
        key = name if name in targets else None
        if name not in RAW and name.startswith(("risk_", "value_")):
            key = name.split("_")[0]
        if key is None:
            continue
        s, z = scores[x], targets[key][x]
        signed = key in ("value", "component_value", "srr_adjusted")
        edges = np.linspace(-1 if signed else 0, 1, 11)
        ix = np.searchsorted(edges[1:-1], s, side="right")
        bins, error = [], 0.0
        for i in np.unique(ix):
            mask = ix == i
            mean, truth = float(s[mask].mean()), float(z[mask].mean())
            error += mask.mean() * abs(mean - truth)
            bins.append([int(i), int(mask.sum()), mean, truth])
        # For signed net, the realized assignment outcome is in {-1,0,1}.
        # Given writer correctness all nonzero outcomes have the same sign.
        out[name] = {
            "bins": bins,
            "predicted": float(s.mean()),
            "observed": float(z.mean()),
            "ece": float(error),
            "bias": float(np.mean(s - z)),
            "squared_error_of_means": float(np.mean((s - z) ** 2)),
            "assignment_squared_error": float(np.mean(s**2 - 2 * s * z + abs(z))),
        }
        if name in ("risk", "value", "component_value", "srr_adjusted"):
            # Compare to training diagnostics with fractional score deciles.
            ranking = Rank(s, np.ones(len(s), bool)).bind(
                np.ones((1, len(s)), int), range(10, 101, 10)
            )
            pred = np.diff(ranking.total(s)[0], prepend=0) * 10 / len(s)
            truth = np.diff(ranking.total(z)[0], prepend=0) * 10 / len(s)
            out[name]["deciles"] = np.column_stack((pred, truth)).tolist()
        if key == "risk":
            _, positions = np.unique(s, return_inverse=True)
            pos = np.bincount(positions, weights=z)
            neg = np.bincount(positions, weights=1 - z)
            out[name]["auroc"] = ratio(pos @ (neg.cumsum() - 0.5 * neg), pos.sum() * neg.sum())
    return out


def curve_for(bank, name, mask, arm, valid=None):
    pool = (bank.valid if valid is None else valid) & mask
    sel = Rank(bank.scores[name], pool).bind(np.ones((1, bank.n), int))
    return {str(b): point(bank, mask, sel.weights(j)[0], name, arm) for j, b in enumerate(RATES)}


def targeting(bank, picks):
    p, q = picks["value"], picks["risk"]
    diff = p - q
    active = np.abs(diff * bank.delta) > 1e-12
    out = {
        "expected_common": float(np.minimum(p, q).sum()),
        "independent_common": float(p @ q),
        "expected_only_value": float(np.maximum(diff, 0).sum()),
        "expected_only_risk": float(np.maximum(-diff, 0).sum()),
        "fractional_items": {k: int(((v > 0) & (v < 1)).sum()) for k, v in picks.items()},
        "different_inputs": int((np.abs(diff) > 1e-12).sum()),
        "contributing_inputs": int(active.sum()),
        "contributing_groups": int(len(set(bank.group[active]))),
        "positive_groups": int(len(set(bank.group[diff * bank.delta > 1e-12]))),
        "negative_groups": int(len(set(bank.group[diff * bank.delta < -1e-12]))),
        "attribution": {k: float(diff @ v / bank.n) for k, v in bank.events(bank.review).items()},
    }
    # Exact bounds for one common binary fill per cell, conditional on the
    # recorded writer triple. Reverse the fill on negative policy differences.
    a = diff * (bank.floor - bank.base.mass[:, 0])
    b = diff * (bank.ceiling - bank.base.mass[:, 0])
    out["fill_limits"] = [float(np.minimum(a, b).mean()), float(np.maximum(a, b).mean())]
    _, inv = np.unique(bank.group, return_inverse=True)
    sums = np.bincount(inv, weights=diff * bank.delta)
    out["net_nonzero_groups"] = int((abs(sums) > 1e-12).sum())
    return out


def tables(bank):
    mask = np.ones(bank.n, dtype=bool)
    curves = {name: curve_for(bank, name, mask, bank.review) for name in bank.scores}
    never = point(bank, mask, np.zeros(bank.n), "", bank.review)
    always = curves["random"]["100"]
    valid_n = int(bank.valid.sum())
    r = bank.split.sum() / valid_n if valid_n else 0.0
    picks = {
        k: Rank(bank.scores[k], bank.valid).bind(np.ones((1, bank.n), int), [10]).weights(0)[0]
        for k in ("value", "risk")
    }
    result = {
        "inputs": bank.n,
        "sources": int(len(set(bank.group))),
        "valid": valid_n,
        "disputed": int(bank.split.sum()),
        "complete": int(bank.complete.sum()),
        "fourth": int(bank.fourth.sum()),
        "missing_confidence": int((bank.valid & np.isnan(bank.confidence)).sum()),
        "feature_wall_proxy": bank.wall_proxy,
        "never": never,
        "always": always,
        "disagreement": point(bank, mask, bank.split.astype(float), "", bank.review),
        "rate_matched_random": point(bank, mask, bank.valid * r, "", bank.review),
        "positive": point(bank, mask, bank.valid * (bank.pred["value"] > 0), "value", bank.review),
        "oracle_positive": point(bank, mask, bank.valid * (bank.delta > 0), "", bank.review),
        "positive_capped_10": point(
            bank, mask, picks["value"] * (bank.pred["value"] > 0), "value", bank.review
        ),
        "standalone": {k: outcomes(v.mass.mean(0), v.work.mean(0)) for k, v in bank.alone.items()},
        "curves": curves,
        "cost_match": {k: cost_table(v, never, always) for k, v in curves.items()},
        "actions": {},
        "action_cost_match": {},
        "on_disagreement": {},
        "on_all_valid": {},
        "strata": {},
        "targeting": targeting(bank, picks),
        "calibration": calibration(bank),
    }
    for name, arm in bank.actions.items():
        if name.startswith("phi_for_") or name == "review":
            continue
        result["actions"][name] = {a: curve_for(bank, a, mask, arm) for a in picks}
        result["action_cost_match"][name] = {
            a: cost_table(curve, never, always) for a, curve in result["actions"][name].items()
        }
        result["on_disagreement"][name] = point(bank, mask, bank.split.astype(float), "", arm)
        result["on_all_valid"][name] = point(bank, mask, bank.valid.astype(float), "", arm)
    if bank.fourth.any():
        for recovery in (False, True):
            key = "panels_recovered" if recovery else "panels"
            result[key] = {
                name: {a: curve_for(bank, a, bank.fourth, arm)["10"] for a in picks}
                for name, arm in bank.actions.items()
                if name == ("recovered" if recovery else "review")
                or (name.startswith("phi_for_") and name.endswith("_recovered") == recovery)
            }
    for key, subset in (
        ("unanimous", bank.unanimous),
        ("split", bank.split),
        ("complete", bank.complete),
    ):
        if not subset.any():
            result["strata"][key] = None
            continue
        result["strata"][key] = {
            "n": int(subset.sum()),
            "errors": int(bank.base.mass[subset, 1].sum()),
            "always": point(bank, subset, subset.astype(float), "", bank.review),
            "fixed_10": {
                a: curve_for(bank, a, subset, bank.review)["10"] for a in (*picks, "random")
            },
            "original_10": {
                a: point(bank, subset, p * subset, a, bank.review) for a, p in picks.items()
            },
        }
    return result
