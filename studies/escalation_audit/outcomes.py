"""Independent full-information scoring after the design is frozen. No policy fit."""

import numpy as np

from .bounds import sharp_bounds
from .comparators import paired_data
from .design import plans
from .exact import SCALES, activity
from .feedback import LINKS, NEW, OLD, TWENTY
from .planning import coeff, tilt


def summarize(x, r):
    low, high = np.quantile(r, [0.025, 0.975]) if np.isfinite(r).all() else (None, None)
    return {
        "estimate": x,
        "low": low,
        "high": high,
        "undefined": int(np.sum(~np.isfinite(r))),
    }


def ratio(a, b):
    return np.divide(
        a,
        b,
        out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
        where=b > 0,
    )


def resample(bank, items, seed, reps):
    """Paired source bootstrap over complete prediction vectors, fixed input estimand."""
    x = np.column_stack(tuple(items.values()))
    groups = bank.scaled(x)
    sizes = bank.scaled(np.ones(bank.n))
    rng = np.random.default_rng(seed)
    vals = np.empty((reps, len(items)))
    for j in range(0, reps, 200):
        m = min(reps - j, 200)
        draws = rng.multinomial(bank.g, np.full(bank.g, 1 / bank.g), m)
        vals[j : j + m] = (draws @ groups) / (draws @ sizes)[:, None]
    return {k: (x[:, j].mean(), vals[:, j]) for j, k in enumerate(items)}


def truth_and_cost(bank, cfg, seed, reps):
    shared = bank.shared_new
    archive = bank.roster == "archive"
    end = {"old": OLD, "partial": shared}
    if not archive:
        end["new"] = NEW
    metrics = {}
    for k, r in end.items():
        metrics[k + "_release"] = (bank.actions(r) >= 0) * 1.0
        metrics[k + "_wrong"] = bank.wrong(r) * 1.0
        metrics[k + "_correct"] = metrics[k + "_release"] - metrics[k + "_wrong"]
    metrics["partial_delta"] = bank.change(shared)
    if not archive:
        metrics["delta"] = bank.change()
        metrics["coverage_delta"] = metrics["new_release"] - metrics["old_release"]
        metrics["reference_midpoint"] = (
            metrics["old_wrong"] + metrics["new_wrong"]
        ) / 2
    sched = []
    if not archive:
        for key, p in plans(cfg).items():
            if key in ("forced", "common"):
                continue
            w = np.array(p.p)
            a = np.column_stack([bank.wrong(r) for r in p.arms]) @ w
            h = np.column_stack([bank.actions(r) < 0 for r in p.arms]) @ w
            mix = w[2:].sum()
            mix_wrong = (
                np.column_stack([bank.wrong(r) for r in p.arms[2:]]) @ w[2:] / mix
            )
            mix_h = (
                np.column_stack([bank.actions(r) < 0 for r in p.arms[2:]]) @ w[2:] / mix
            )
            metrics[key + "_wrong"] = a
            metrics[key + "_review"] = h
            metrics[key + "_mix_delta"] = mix_wrong - metrics["reference_midpoint"]
            p0 = p.p[0] + mix / 2
            ref_h = 1 - p0 * metrics["old_release"] - (1 - p0) * metrics["new_release"]
            ref_wrong = p0 * metrics["old_wrong"] + (1 - p0) * metrics["new_wrong"]
            metrics[key + "_excess"] = a - ref_wrong
            metrics[key + "_excess_reviews"] = h - ref_h
            sched.append(
                {
                    "design": key,
                    "assigned_mix": mix,
                    "wrong": a.mean(),
                    "release": 1 - h.mean(),
                    "review": h.mean(),
                    "mixed_wrong": mix_wrong.mean(),
                    "mixed_review": mix_h.mean(),
                    "replaces_old_delta": (a - metrics["old_wrong"]).mean(),
                    "replaces_new_delta": (a - metrics["new_wrong"]).mean(),
                    "vs_matched_endpoints": (a - ref_wrong).mean(),
                    "review_delta": (h - ref_h).mean(),
                    "loss_vs_endpoints": 100 * (a - ref_wrong).mean()
                    + (h - ref_h).mean()
                    + 0.01 * (p.expected_calls - 3),
                }
            )
    ci = resample(bank, metrics, seed, reps)
    for k in end:
        ci[k + "_given_release"] = tuple(
            ratio(a, b)
            for a, b in zip(ci[k + "_wrong"], ci[k + "_release"], strict=True)
        )
    if not archive:
        ci["conditional_delta"] = tuple(
            a - b
            for a, b in zip(
                ci["new_given_release"], ci["old_given_release"], strict=True
            )
        )
    return ci, sched


def metric_rows(ci):
    return [dict(metric=k, **summarize(*pair)) for k, pair in ci.items()]


def scorecard(bank):
    arms = (
        (OLD, bank.shared_new)
        if bank.roster == "archive"
        else (*TWENTY, *LINKS, bank.shared_new)
    )
    rows = []
    for r in dict.fromkeys(arms):
        votes = bank.votes[:, r]
        answer = bank.actions(r)
        auto = int((answer >= 0).sum())
        w = int(bank.wrong(r).sum())
        rows.append(
            {
                "roles": "".join(map(str, r)),
                "n": bank.n,
                "g": bank.g,
                "release": auto,
                "wrong": w,
                "correct": auto - w,
                "review": bank.n - auto,
                "invalid": int(np.sum(np.any(votes < 0, axis=1))),
                "wrong_per_input": w / bank.n,
                "wrong_given_release": w / auto if auto else None,
            }
        )
    return rows


def identified(bank):
    a, b, h = paired_data(bank)
    low, hi = sharp_bounds(
        bank.votes[:, OLD], bank.votes[:, NEW], bank.truth, bank.classes
    )
    prop = np.bincount(bank.truth, minlength=bank.classes) / bank.n
    ext_low, ext_hi = sharp_bounds(
        bank.votes[:, OLD], bank.votes[:, NEW], bank.truth, bank.classes, prior=prop
    )
    d = bank.change()
    q = (h == 3).mean()
    mid = float((d * (h != 3)).mean())
    if (
        not low - 1e-10 <= ext_low <= d.mean() + 1e-10
        or not d.mean() - 1e-10 <= ext_hi <= hi + 1e-10
    ):
        raise ArithmeticError("sharp bound violation")
    if (
        not low - 1e-10 <= mid - q <= d.mean() + 1e-10
        or not d.mean() - 1e-10 <= mid + q <= hi + 1e-10
    ):
        raise ArithmeticError("shadow bound violation")
    return {
        "delta": d.mean(),
        "low": low,
        "high": hi,
        "prevalence_low": ext_low,
        "prevalence_high": ext_hi,
        "shadow_low": mid - q,
        "shadow_high": mid + q,
        "both_defer": int(np.sum((a < 0) & (b < 0))),
        "only_old": int((h == 1).sum()),
        "only_new": int((h == 2).sum()),
        "conflict": int((h == 3).sum()),
        "conflict_both_wrong": int(np.sum((h == 3) & (d == 0))),
        "total_changed": int((h > 0).sum()),
        "incidence": q,
    }


def sample_prices(bank, profiles):
    """Empirical factor per independent arrival, with a separate group correction."""
    rows = []
    for k, p in profiles.items():
        z = bank.scaled(p.value.T).T
        delta = bank.change(p.new)
        v = coeff(p, np.ones(bank.n) / bank.n)
        c = p.resources()
        if p.interval:
            continue
        # Sampling whole new groups and dividing by the common number of inputs.
        cluster = (
            np.sum(z.var(axis=1, ddof=1) / p.p)
            - z.sum(axis=0).var(ddof=1)
            + bank.scaled(delta - delta.mean()).var(ddof=1)
        )
        for cost in (0.001, 0.01, 0.1, 1.0):
            rows.append(
                {
                    "design": k,
                    "change": "shared" if p.new != NEW else "turnover",
                    "cost_per_call": cost,
                    "iid": v,
                    "group_coefficient": cluster,
                    "per_input_cluster": cluster * bank.n / bank.g,
                    "votes": c["calls"],
                    "paid": c["labels"],
                    "incremental": c["extra"],
                    "vote_product": v * c["calls"],
                    "total_product": v * (c["calls"] * cost + c["labels"]),
                    "incremental_product": v * (c["calls"] * cost + c["extra"]),
                    "sequential_product": v * (c["sequential"] * cost + c["labels"]),
                }
            )
    return rows


def transfer(bank, profiles, cfg):
    """Fixed horizons transported to a reweighted empirical law. Not held-out trials."""
    from scipy.stats import norm

    from .exact import exact_operating
    from .planning import GATE_Z

    rows = []
    d = bank.change()
    active = {k: activity(bank, k) for k in SCALES}
    for shift in (-0.01, 0, 0.01):
        if (
            (d == 1).sum() == 0
            or (d == -1).sum() == 0
            or abs(d).mean() + 1e-12 < abs(shift)
        ):
            rows.append({"shift": shift, "design": "no_support", "n": 0})
            continue
        w = tilt(d, shift)
        for key, n in cfg["horizons"].items():
            if key == "common":
                continue
            if key.startswith("iid_"):
                k = key[4:]
                q = 1.0 if k == "eight" else float(w @ active[k])
                cf = SCALES[k] ** 2 * q - shift**2
                correct, wrong, remain = exact_operating(n, shift, q, k)
                basis = "iid_exact"
            else:
                p = profiles[key]
                cf = coeff(p, w)
                s = np.sqrt(cf / n)
                if s <= 1e-12:
                    rows.append(
                        {"shift": shift, "design": key, "n": n, "basis": "degenerate"}
                    )
                    continue
                good = norm.cdf(abs(shift) / s - GATE_Z)
                bad = norm.cdf(-abs(shift) / s - GATE_Z)
                correct, wrong = (good, bad) if shift else (0.0, good + bad)
                remain = 1 - correct - wrong
                basis = "iid_normal"
            rows.append(
                {
                    "shift": shift,
                    "design": key,
                    "n": n,
                    "basis": basis,
                    "coefficient": cf,
                    "decisive": correct,
                    "wrong": wrong,
                    "undecided": remain,
                }
            )
    return rows


def metric_average(tasks):
    names = set.intersection(*(set(cell) for cell in tasks))
    return {
        k: tuple(np.mean([cell[k][j] for cell in tasks], axis=0) for j in (0, 1))
        for k in sorted(names)
    }
