"""Public aggregate estimator. Call only after the local prediction and join gates."""

import numpy as np

from .bank import Bank
from .ranking import source_draws
from .resampling import TEN, average, draws, interval, summarize
from .schema import CPU_PRICE, NEW, OLD, RATES, SEED, WRITERS, number, validate
from .tables import tables


def _difference(est):
    return (est["gain", "value"] - est["gain", "risk"])[:, TEN]


def _links(rows, links):
    graph = {}
    for edge in links:
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            raise ValueError("Expected source link pairs")
        a, b = edge
        if any(not isinstance(x, str) or not x.strip() for x in edge):
            raise ValueError("Invalid source link")
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    # Form components before intersection, retaining paths via omitted cases.
    home = {p["olmo"]["group"]: c for c, pairs in rows.items() for p in pairs}
    filtered = {c: [] for c in rows}
    while graph:
        nodes = set()
        stack = [next(iter(graph))]
        while stack:
            g = stack.pop()
            if g not in nodes:
                nodes.add(g)
                stack.extend(graph.pop(g))
        selected = sorted(nodes & home.keys())
        if len({home[g] for g in selected}) > 1:
            raise ValueError("Source links cross task strata")
        if len(selected) > 1:
            filtered[home[selected[0]]].extend((selected[0], g) for g in selected[1:])
    return filtered


def analyze(rows, *, reps=10000, seed=SEED, links=(), cpu_usd_per_s=CPU_PRICE):
    """Return only aggregate evidence. Inputs are the sealed joined row dictionaries."""
    if type(reps) is not int or reps <= 0 or not number(cpu_usd_per_s):
        raise ValueError("Invalid repetitions or feature price")
    tasks, axes = validate(rows)
    linked = _links(tasks, links)
    rng = np.random.default_rng(seed)
    # A separate stream prevents reuse of another task's unlinked draws if
    # the first merged task comes after one or more unaffected strata.
    alt = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    report = {
        "reps": reps,
        "seed": seed,
        "budgets_percent_valid": list(RATES),
        "cpu_usd_per_s": cpu_usd_per_s,
        "interval_key": "[estimate, lower, upper], paired 95% percentile, _pp denotes points",
        "primary_pp": None,
        "primary_linked_pp": None,
        "by_task": {},
        "macro": {},
    }
    suites = {"new": NEW, "old": OLD, "published": (*NEW, *OLD)}
    cache, extra = {}, {}
    for c, pairs in tasks.items():
        freq, groups = source_draws(pairs, rng, reps)
        more, components = (
            source_draws(pairs, alt, reps, linked[c]) if linked[c] else (None, groups)
        )
        cell = {"groups": groups, "components": components}
        paired = {}
        for w in WRITERS:
            bank = Bank([p[w] for p in pairs], axes, cpu_usd_per_s)
            est = draws(bank, freq)
            paired[w] = _difference(est)
            if c != "stints":
                cache[c, w] = est
            sensitivity = paired[w] if more is None else _difference(draws(bank, more, True))
            extra[c, w] = sensitivity
            cell[w] = {**tables(bank), **summarize(est), "linked_pp": interval(sensitivity)}
        cell["olmo_minus_qwen_pp"] = interval(paired["olmo"] - paired["qwen"])
        cell["equal_writer_pp"] = interval((paired["olmo"] + paired["qwen"]) / 2)
        report["by_task"][c] = cell
    for label, corpora in suites.items():
        if not set(corpora) <= tasks.keys():
            continue
        joint = {w: average([cache[c, w] for c in corpora]) for w in WRITERS}
        report["macro"][label] = {
            **{w: summarize(x) for w, x in joint.items()},
            "equal_writers": summarize(average(list(joint.values()))),
            "olmo_minus_qwen_pp": interval(_difference(joint["olmo"]) - _difference(joint["qwen"])),
        }
    if set(NEW) <= tasks.keys():
        primary = [_difference(cache[c, "olmo"]) for c in NEW]
        dist = np.mean(primary, axis=0)
        report["primary_pp"] = interval(dist)
        report["primary_linked_pp"] = interval(np.mean([extra[c, "olmo"] for c in NEW], axis=0))
        report["primary_precision"] = {
            "bootstrap_sd_pp": float(np.std(dist[1:]) * 100),
            "nonzero_draws": int((np.abs(dist[1:]) > 1e-12).sum()),
            "leave_one_task_out_pp": {
                c: interval(np.mean([primary[j] for j in range(len(NEW)) if i != j], axis=0))
                for i, c in enumerate(NEW)
            },
            "excludes_zero_above": bool(report["primary_pp"][1] > 1e-8),
            "excludes_zero_below": bool(report["primary_pp"][2] < -1e-8),
        }
    return report


__all__ = ["analyze"]
