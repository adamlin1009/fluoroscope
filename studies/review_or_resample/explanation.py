"""Secondary, paired accounting on the natural, split-triggered decisions only."""

import math

import numpy as np

from . import analysis as base

COMPARISONS = (
    "review_minus_sample6",
    "review_minus_fresh_panel",
    "fresh_panel_minus_sample6",
    "review_minus_writer3",
    "sample6_minus_writer3",
)
WRITERS = (*base.WRITERS, "equal_writers")


def _components(bank):
    """One row per source. Preserve all 20 starts and all assignment probabilities."""
    initial = bank.drafts[:, base.ref.TRIPLES]
    split = (initial.min(2) == 0) & (initial.max(2) == 1)
    advice = bank.drafts[:, base.ref.ROUTES]
    replies = bank.reads[:, np.arange(3), base.ref.ROUTES]
    blind = bank.blind[:, None, None, :]
    # Axes are source, triple, assignment and finally [correct, issued].
    # Decisions invariant across triples or assignments use singleton axes.
    review = base._masses(replies)
    fresh = base._masses(blind)
    sample = base._masses(bank.drafts)[:, None, None, :]
    writer = base._masses(initial)[:, :, None, 0]
    out = {"trigger": split.mean(1)}

    def record(key, **parts):
        for name, value in parts.items():
            out[key + ":" + name] = (split[:, :, None] * value).mean((1, 2))

    for key, (left, right) in zip(
        COMPARISONS[:3], ((review, sample), (review, fresh), (fresh, sample)), strict=True
    ):
        lc, li = left[..., 0], left[..., 1]
        rc, ri = right[..., 0], right[..., 1]
        record(
            key,
            both_issued=lc * ri - rc * li,
            left_only=lc * (1 - ri),
            right_only=-rc * (1 - li),
            net=lc - rc,
        )

    for key, policy in zip(COMPARISONS[3:], (review, sample), strict=True):
        correct, issued = policy[..., 0], policy[..., 1]
        record(
            key,
            rescued=(1 - writer) * correct,
            spoiled=writer * (issued - correct),
            correct_deferred=writer * (1 - issued),
            wrong_deferred=(1 - writer) * (1 - issued),
            net=correct - writer,
        )

    def check(actual, expected):
        if not np.allclose(actual, expected, atol=1e-12, rtol=0):
            raise ArithmeticError("Inconsistent source decomposition")

    for key in COMPARISONS:
        x = base._prefix(out, key)
        if "both_issued" in x:
            check(x["net"], x["both_issued"] + x["left_only"] + x["right_only"])
        else:
            check(x["net"], x["rescued"] - x["spoiled"] - x["correct_deferred"])
    net, advice_net, panel_net, review_gain, sample_gain = (out[k + ":net"] for k in COMPARISONS)
    check(net, advice_net + panel_net)
    check(net, review_gain - sample_gain)

    # Individual matched calls. Do not condition on other readers' availability.
    paired = (replies >= 0) & (blind >= 0)
    for bit, status in enumerate(("draft_wrong", "draft_correct")):
        offered = split[:, :, None, None] & (advice == bit)
        observed = offered & paired
        for name, indicator in (
            ("offered", offered),
            ("matched", observed),
            ("assisted", observed & (replies == bit)),
            ("unaided", observed & (blind == bit)),
        ):
            out[f"{status}:{name}"] = indicator.mean((1, 2))
    return out


def _summary(cell):
    raw = {k: base._prefix(cell, k) for k in COMPARISONS}
    raw["split_rate"] = cell["trigger"]
    raw["agreement"] = {}
    for status in ("draft_wrong", "draft_correct"):
        counts = base._prefix(cell, status)
        readers = {}
        for j, name in enumerate((*base.READERS, "pooled")):
            offered, matched, assist, blind = (
                counts[k][:, j] if name != "pooled" else counts[k].mean(1)
                for k in ("offered", "matched", "assisted", "unaided")
            )
            readers[name] = {
                "paired_coverage": base._divide(matched, offered),
                "assisted": base._divide(assist, matched),
                "unaided": base._divide(blind, matched),
                "difference": base._divide(assist - blind, matched),
            }
        raw["agreement"][status] = readers
    return base._intervals(raw)


def analyze(rows, reps=10000, seed=730109):
    """Use the same paired source draws as analysis.run and return only aggregates."""
    rows = list(rows)
    if not rows or type(reps) is not int or reps <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("Expected rows, a positive replicate count and a nonnegative seed")
    tasks, _ = base._validate(rows)
    draws = base._draws(tasks, reps, seed)
    report = {
        "seed": seed,
        "reps": reps,
        "interval_key": "[point, lower, upper] in percent or percentage points",
        "by_task": {},
    }
    cache = {}
    for corpus in base.PUBLIC:
        if corpus not in tasks:
            continue
        task = tasks[corpus]
        cells = {
            w: base._project(_components(task.writers[w]), task.group_index, draws[corpus])
            for w in base.WRITERS
        }
        cells["equal_writers"] = base._average(list(cells.values()))
        report["by_task"][corpus] = {w: _summary(v) for w, v in cells.items()}
        cache[corpus] = cells
    if len(cache) == len(base.PUBLIC):
        report["five_task"] = {
            w: _summary(base._average([task[w] for task in cache.values()])) for w in WRITERS
        }
    else:
        report["missing_corpora"] = sorted(set(base.PUBLIC) - cache.keys())
    return report


def verify(report, original, *, gold=None, transfer=None):
    """Check shared fields against analysis.run and, optionally, both separate point audits."""
    if any(report[k] != original[k] for k in ("seed", "reps")):
        raise ValueError("Different bootstrap settings")
    tasks = set(original["by_task"]) & set(base.PUBLIC)
    full = len(tasks) == len(base.PUBLIC)
    if report["by_task"].keys() != tasks or ("five_task" in report) != full:
        raise ValueError("Mismatched published suites")
    comparisons, maximum = 0, 0.0

    def check(x, y):
        nonlocal comparisons, maximum
        for a, b in zip(x, y, strict=True):
            error = abs(a - b)
            if not math.isfinite(error) or error > 1e-9:
                raise ArithmeticError("Aggregate decomposition differs from original score")
            comparisons += 1
            maximum = max(maximum, error)

    def compare(x, y):
        check(x["split_rate"], y["rates"]["trigger"])
        for target in ("sample6", "fresh_panel", "writer3"):
            check(x["review_minus_" + target]["net"], y["review_minus"][target]["correct"])
        for k, v in x["review_minus_writer3"].items():
            check(v, y["transitions"]["split"]["per_input"][k])
        direct = x["review_minus_sample6"]
        tr = y["transitions"]["vs_sample"]["per_input"]
        check(direct["left_only"], tr["deferred_correct"])
        # Negating a signed contribution exchanges the lower and upper quantiles.
        check(direct["right_only"], [-tr["correct_deferred"][i] for i in (0, 2, 1)])
        check([direct["both_issued"][0]], [tr["rescued"][0] - tr["spoiled"][0]])
        for key, left, right in (
            ("fresh_panel_minus_sample6", "fresh_panel", "sample6"),
            ("sample6_minus_writer3", "sample6", "writer3"),
        ):
            policies = y["policies"]
            check(
                [x[key]["net"][0]], [policies[left]["correct"][0] - policies[right]["correct"][0]]
            )

    for c in tasks:
        for w in WRITERS:
            compare(report["by_task"][c][w], original["by_task"][c]["writers"][w]["all20"])
    if full:
        for w in WRITERS:
            cell = report["five_task"][w]
            compare(cell, original["suites"]["five_task"][w]["all20"])
            check(
                cell["review_minus_sample6"]["net"],
                original["primary"]["review_minus_sample6_pp"][w],
            )
    if transfer is not None and gold is None:
        raise ValueError("The transfer comparison requires the independent label audit")
    if gold is not None and full:
        x = report["five_task"]["equal_writers"]["review_minus_sample6"]["net"][0]
        check([x], [gold["review_minus_sample6"]["correct_pp"]])
    if transfer is not None:
        if set(base.PUBLIC[2:]) <= tasks:
            check([transfer["primary_pp"][0]], [gold["value_minus_risk"]["correct_pp"]])
        elif transfer["primary_pp"] is not None:
            raise ValueError("Unexpected transfer estimate on an incomplete suite")
    return {"comparisons": comparisons, "max_abs_difference_pp": maximum}
