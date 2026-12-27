"""Matched policy contrasts from the same source weights, across writers and axes."""

import numpy as np

from .bank import COLUMNS, USD
from .ranking import Rank
from .schema import RATES
from .tables import align

TEN = RATES.index(10)
HEADS = ("value", "risk")
CORE = (*HEADS, "confidence", "disagreement", "random")


def divide(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def _operating(bank, estimate, f, name, selected):
    """f includes source multiplicity and full denominator, selected includes routing."""
    review, base = bank.review, bank.base
    deployed = (f - selected) @ base.mass + selected @ review.mass
    cost = f @ base.work + selected @ review.work
    if name in bank.pred:
        cost += f @ bank.feature
    correct, wrong, defer = deployed.T
    coverage = correct + wrong
    metrics = {
        **dict(zip(COLUMNS, cost.T, strict=True)),
        "correct": correct,
        "wrong": wrong,
        "defer": defer,
        "coverage": coverage,
        "accuracy": divide(correct, coverage),
        "reviewed": selected.sum(axis=1),
        "unanimous_reviewed": selected @ bank.unanimous,
    }
    metrics["tokens"] = metrics["input"] + metrics["output"]
    metrics["retries"] = metrics["calls"] - metrics["nominal"]
    metrics["cache_fraction"] = divide(metrics["cached"], metrics["input"])
    for key, column in bank.events(review).items():
        metrics[key] = selected @ column
        metrics["unanimous_" + key] = selected @ (column * bank.unanimous)
    metrics["net_per_review"] = divide(metrics["net"], metrics["reviewed"])
    metrics["corrected_per_review"] = divide(metrics["corrected"], metrics["reviewed"])
    metrics["recall_errors"] = divide(metrics["detected"], f @ base.mass[:, 1])
    metrics["recall_unanimous_errors"] = divide(
        metrics["unanimous_detected"], f @ (base.mass[:, 1] * bank.unanimous)
    )
    metrics["net_per_1000_extra_calls"] = divide(
        1000 * metrics["net"], selected @ review.work[:, 0]
    )
    for key, value in metrics.items():
        estimate[name, key] = value
    target = base.mass[:, 1] if name == "risk" else bank.delta
    gap = bank.pred[name] - target
    estimate["calibration", name + "_bias"] = divide(f @ (gap * bank.valid), f @ bank.valid)
    estimate["calibration", name + "_selected_bias"] = divide(selected @ gap, metrics["reviewed"])
    estimate["calibration", name + "_squared_error"] = divide(
        f @ (gap**2 * bank.valid), f @ bank.valid
    )


def _subsets(bank, estimate, freq, f, picks):
    diff = picks["value"] - picks["risk"]
    # Split mass contains no invalid writer triples. Empty strata contribute
    # exactly zero to the full-population decomposition.
    allocation = np.zeros(len(freq))
    for name, mask in (("unanimous", bank.unanimous), ("split", bank.split)):
        expected = np.nan_to_num(divide(f @ (mask * bank.delta), f @ mask))
        between = (diff @ mask) * expected
        exact = diff @ (mask * bank.delta)
        estimate["targeting", name + "_allocation"] = between
        estimate["targeting", name + "_within"] = exact - between
        allocation += between
    estimate["targeting", "allocation"] = allocation
    estimate["targeting", "within"] = diff @ bank.delta - allocation
    error = bank.base.mass[:, 1]
    good = bank.base.mass[:, 0]
    repair_rate = np.nan_to_num(divide(f @ (bank.delta * error), f @ error))
    loss_rate = np.nan_to_num(divide(-f @ (bank.delta * good), f @ good))
    capture = (repair_rate + loss_rate) * (diff @ error)
    estimate["targeting", "writer_error_capture"] = capture
    estimate["targeting", "within_writer_outcomes"] = diff @ bank.delta - capture
    for key, mask in (
        ("unanimous", bank.unanimous),
        ("split", bank.split),
        ("complete", bank.complete),
        ("fourth", bank.fourth),
    ):
        if not mask.any():
            continue
        den = f @ mask
        selected = []
        for name in HEADS:
            bound = Rank(bank.scores[name], bank.valid & mask).bind(freq, [10])
            q = f * bound.weights(0)
            selected.append(q)
            if key in ("unanimous", "split"):
                for event in ("detected", "corrected", "spoiled", "lost", "net"):
                    column = bank.events(bank.review)[event]
                    estimate[key, f"{name}_{event}"] = divide(q @ column, den)
        d = selected[0] - selected[1]
        estimate[key, "value_minus_risk"] = divide(d @ bank.delta, den)
        if key == "fourth":
            recovered = bank.actions["recovered"].mass[:, 0] - bank.base.mass[:, 0]
            estimate[key, "recovered_value_minus_risk"] = divide(d @ recovered, den)
            for j, arm in bank.actions.items():
                if j.startswith("phi_for_"):
                    delta = arm.mass[:, 0] - bank.base.mass[:, 0]
                    original = recovered if j.endswith("_recovered") else bank.delta
                    estimate[key, j] = divide(d @ delta, den)
                    estimate[key, j + "_minus_original"] = divide(d @ (delta - original), den)


def _block(bank, freq, ranks, sensitivity):
    n = freq.sum(axis=1, keepdims=True)
    f = freq / n
    estimate = {}
    picks = {}
    span = f @ (bank.valid * bank.review.work[:, USD])
    feature = f @ bank.feature[:, USD]
    for name, rank in ranks.items():
        sel = rank.bind(freq)
        gain = sel.total(bank.delta) / n
        estimate["gain", name] = gain
        if sensitivity or name not in CORE:
            continue
        usd = sel.total(bank.review.work[:, USD]) / n
        if name in bank.pred:
            usd += feature[:, None]
        correct = (f @ bank.base.mass[:, 0])[:, None] + gain
        defer = (f @ bank.base.mass[:, 2])[:, None] + sel.total(bank.review.mass[:, 2]) / n
        estimate["absolute", name + "_correct"] = correct
        estimate["absolute", name + "_defer"] = defer
        estimate["absolute", name + "_wrong"] = 1 - correct - defer
        estimate["absolute", name + "_usd"] = (f @ bank.base.work[:, USD])[:, None] + usd
        matched, area = align(usd, gain, span)
        estimate["matched", name] = matched
        estimate["area", name] = area
        if name in HEADS:
            selected = f * sel.weights(TEN)
            picks[name] = selected
            _operating(bank, estimate, f, name, selected)
            for action, arm in bank.actions.items():
                if action == "review" or action.startswith("phi_for_"):
                    continue
                delta = arm.mass[:, 0] - bank.base.mass[:, 0]
                estimate["actions", f"{action}_{name}"] = selected @ delta
                # Cost matching uses the original ranking over all six
                # capacities, independently of the realized intervention cost.
                if name == "value" and action in ("sample6", "stop5", "blind", "solo", "adasc"):
                    cost = sel.total(arm.work[:, USD]) / n + feature[:, None]
                    y, _ = align(cost, sel.total(delta) / n, span)
                    estimate["alternatives", action] = y[:, TEN]
    if sensitivity:
        return estimate
    _subsets(bank, estimate, freq, f, picks)
    valid = f @ bank.valid
    split = f @ bank.split
    matched_rate = np.nan_to_num(divide(split, valid))
    natural = f @ (bank.split * bank.delta)
    always = f @ (bank.valid * bank.delta)
    estimate["natural", "disagreement_minus_never"] = natural
    estimate["natural", "disagreement_minus_random"] = natural - matched_rate * always
    estimate["natural", "disagreement_minus_always"] = natural - always
    estimate["natural", "positive_minus_never"] = f @ (
        bank.valid * (bank.pred["value"] > 0) * bank.delta
    )
    estimate["natural", "positive_capped_10_minus_never"] = picks["value"] @ (
        (bank.pred["value"] > 0) * bank.delta
    )
    estimate["natural", "always_minus_never"] = always
    for name, arm in bank.alone.items():
        estimate["standalone", name] = f @ (arm.mass[:, 0] - bank.base.mass[:, 0])
    for name in ("sample6", "sample5", "adasc", "stop5", "blind", "solo"):
        arm = bank.actions[name]
        delta = arm.mass[:, 0] - bank.base.mass[:, 0]
        estimate["standalone", name + "_all_valid"] = f @ (bank.valid * delta)
        estimate["standalone", name + "_on_split"] = f @ (bank.split * delta)
    return estimate


def draws(bank, freq, sensitivity=False):
    ranks = {
        name: Rank(scores, bank.valid)
        for name, scores in bank.scores.items()
        if not sensitivity or name in HEADS
    }
    out = {}
    for start in range(0, len(freq), 256):
        block = _block(bank, freq[start : start + 256], ranks, sensitivity)
        for k, x in block.items():
            if not start:
                out[k] = np.empty((len(freq), *x.shape[1:]))
            out[k][start : start + len(x)] = x
    return out


def average(collection):
    """Combine policies only after fitting each task and writer separately."""
    keys = set.intersection(*(set(d) for d in collection))
    return {k: sum(d[k] for d in collection) / len(collection) for k in sorted(keys)}


def interval(x, scale=100.0):
    if not np.isfinite(x[0]):
        return None
    if not np.isfinite(x).all():
        return [float(x[0] * scale), None, None]
    limits = np.quantile(x[1:], [0.025, 0.975], method="linear")
    return [float(x[0] * scale), *(limits * scale).tolist()]


def summarize(est):
    """Summarize once, using paired differences before taking any percentiles."""
    rv, rr = (est["gain", head] for head in HEADS)
    never = np.zeros_like(rv)
    always = est["natural", "always_minus_never"][:, None]
    out = {
        "contrasts_pp": {},
        "gain_pp": {},
        "absolute": {},
        "operating_10": {},
        "sensitivity_10_pp": {},
    }
    unavailable = {}

    def section(name):
        return {k: v for (code, k), v in est.items() if code == name}

    def pack(name, series, scale=100.0):
        result = {}
        for k, x in series.items():
            missed = int((~np.isfinite(x[1:])).sum())
            if missed:
                unavailable[name + "/" + k] = missed
            result[k] = interval(x, scale)
        return result

    for j, b in enumerate(RATES):
        out["gain_pp"][str(b)] = {k: interval(v[:, j]) for k, v in section("gain").items()}
        out["absolute"][str(b)] = {
            k: interval(v[:, j], 1.0) for k, v in section("absolute").items()
        }
        comparisons = {
            f"value_minus_{k}": rv - v for k, v in section("gain").items() if k != "value"
        }
        comparisons.update(
            value_minus_never=rv - never,
            risk_minus_never=rr - never,
            value_minus_always=rv - always,
        )
        for v, r in (("value_raw", "risk_same_penalty"), ("value_boost", "risk_boost")):
            if ("gain", v) in est and ("gain", r) in est:
                comparisons[v + "_minus_" + r] = est["gain", v] - est["gain", r]
        out["contrasts_pp"][str(b)] = {k: interval(x[:, j]) for k, x in comparisons.items()}
    for k in HEADS:
        out["operating_10"][k] = pack(k, section(k), 1.0)
    diff = {k: v - est["risk", k] for k, v in section("value").items()}
    out["operating_10"]["value_minus_risk"] = pack("difference", diff, 1.0)
    out["calibration_intervals"] = pack("calibration", section("calibration"), 1.0)
    for k in ("targeting", "unanimous", "split", "complete", "fourth"):
        out["sensitivity_10_pp"][k] = pack(k, section(k))
    actions = section("actions")
    for action in list(actions):
        if action.endswith("_value"):
            k = action.removesuffix("_value")
            d = actions[action] - actions[k + "_risk"]
            actions[k + "_value_minus_risk"] = d
            actions[k + "_review_minus_action"] = rv[:, TEN] - actions[action]
            if k == "recovered":
                actions["recovery_change"] = d - (rv[:, TEN] - rr[:, TEN])
    out["actions_10_pp"] = pack("actions", actions)
    out["natural_pp"] = pack("natural", section("natural"))
    out["value_10_minus_baseline_pp"] = pack(
        "baseline", {k: rv[:, TEN] - v for k, v in section("standalone").items()}
    )
    out["cost_matched_pp"] = {}
    for j, b in enumerate(RATES):
        matches = {k: v[:, j] for k, v in section("matched").items()}
        if j == TEN:
            matches.update(section("alternatives"))
        diff = {
            f"value_minus_{k}": matches["value"] - v for k, v in matches.items() if k != "value"
        }
        out["cost_matched_pp"][str(b)] = pack("matched" + str(b), {**matches, **diff})
    area = section("area")
    out["normalized_area_gain_pp"] = pack(
        "area", {**area, "value_minus_risk": area["value"] - area["risk"]}
    )
    out["undefined_draws"] = unavailable
    return out
