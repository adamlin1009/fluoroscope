"""Rebuild the small released-count deductions and independently audit the scored old joins."""

import csv
import json
from pathlib import Path

import numpy as np

from studies.review_value.predictor.archive import DATA, PUBLIC, SIZES, SUMMARY, checked
from .design import A, B, C, DISTRIBUTED, SHARED, TOTAL, U, W, counts, index, require

HERE = Path(__file__).resolve().parent


def public_counts(task):
    """Use only released evidence. Recover integer support by feasible margins."""
    manifest = json.loads(checked(PUBLIC / "results/summary.json", SUMMARY))
    release = json.loads(checked(PUBLIC / f"results/{task}.json", manifest["tasks"][task]))
    natural = release["natural"]
    cells = natural["by_category"]
    split = cells["different_verdicts"]
    n, ns = natural["n"], split["n"]
    _, _, two, three = natural["mechanism"]["varying"]
    missed = sum(x["at_least_two"] - x["sensitive"] for x in cells.values())
    ms = split["at_least_two"] - split["sensitive"]
    # Number of three-row cases in the split, consistent with all released margins used.
    feasible = [
        x
        for x in range(ns + 1)
        if ms <= x <= min(three, split["at_least_two"])
        and 0 <= split["at_least_two"] - x <= two
        and three - x >= missed - ms
    ]
    require(feasible and n == sum(natural["mechanism"]["varying"]), "Infeasible old counts")
    with (PUBLIC / "report/tables/original.csv").open() as f:
        effects = {
            r["contrast"]: float(r["effect_pp"])
            for r in csv.DictReader(f)
            if r["task"] == task and int(r["n"]) == n
        }
    signed = effects["primary_distinct_minus_shared"] - 1.5 * effects["iid_minus_shared"]

    stress = release["advice"]
    patterns = {p["pattern"]: p["correct_on_complete"] for p in stress["patterns"]}
    require(len(patterns) == 8, "Advice patterns")
    # A has 2 all-correct, 1 all-wrong and 6 single-bad assignments.
    # B has 6 all-correct and 6 each with one or two bad recommendations.
    sums = [sum(v for pattern, v in patterns.items() if pattern.count("1") == k) for k in range(4)]
    left = 2 * sums[0] + 2 * sums[1] + sums[3]
    right = 6 * sums[0] + 2 * (sums[1] + sums[2])
    m = stress["complete"]
    return dict(
        task=task,
        complete=n,
        moving=three,
        missed=missed,
        absolute_pp=100 * (2 * three - missed) / (9 * n),
        oracle_pp=200 * three / (9 * n),
        signed_from_old_pp=round(signed, 10),
        complete_splits=ns,
        at_least_two_split=split["at_least_two"],
        sensitive_old_split=split["sensitive"],
        missed_split=ms,
        movers_lower=min(feasible),
        movers_upper=max(feasible),
        lower_pp=100 * (2 * min(feasible) - ms) / (9 * ns),
        upper_pp=100 * (2 * max(feasible) - ms) / (9 * ns),
        artificial_n=m,
        stress_a_pct=100 * left / (9 * m),
        stress_b_pct=100 * right / (18 * m),
        stress_delta_correct_pp=100 * (2 * left - right) / (18 * m),
        stress_delta_unsafe_pp=100 * (2 * left - right) / (36 * m),
    )


def old(task):
    receipt = json.loads(checked(PUBLIC / "results/summary.json", SUMMARY))
    payload = checked(
        DATA / f"draft_eval/private/joined/{task}.jsonl", receipt["access"]["signed"][task]
    )
    rows = list(map(json.loads, payload.splitlines()))
    require(len({r["group"] for r in rows}) == len(rows) == SIZES[task], "Incomplete old release")
    y = np.array([r["label"] for r in rows])
    require(set(y) == {0, 1}, "Nonbinary reference")

    def ballots(key):
        x = np.array([r[key] for r in rows], dtype=object)
        require(set(x.flat) <= {0, 1, None}, "Invalid release ballots")
        truth = y.reshape(len(y), *([1] * (x.ndim - 1)))
        return np.where(x == None, 2, x == truth).astype(np.int8)  # noqa: E711

    v, d, advice = map(ballots, ("votes", "drafts", "signals"))
    valid = np.all(d != 2, axis=-1)
    split = valid & (np.ptp(d, axis=-1) > 0)
    ok = valid & np.all(v != 2, axis=(1, 2))
    complete = split & ok
    natural = counts()[index(v)]
    gap = natural[:, A] - natural[:, B]
    moved = gap[:, C] != 0
    old_diff = natural[:, SHARED, C] != natural[:, DISTRIBUTED, C]
    varying = np.sum(np.ptp(v, axis=2) > 0, axis=1)
    # Treat the first two hypothetical slots as correct, last as wrong.
    matched = (advice != 2).all(axis=(1, 2))
    order = np.column_stack((y, y, 1 - y))
    artificial = counts()[index(np.take_along_axis(advice, order[:, None, :], axis=2)[matched])]
    what = public_counts(task)
    numbers = {
        "complete": ok,
        "moving": ok & moved,
        "missed": ok & moved & ~old_diff,
        "complete_splits": complete,
        "missed_split": complete & moved & ~old_diff,
        "at_least_two_split": complete & (varying >= 2),
        "sensitive_old_split": complete & old_diff,
        "artificial_n": matched,
    }
    for k, mask in numbers.items():
        require(int(mask.sum()) == what[k], f"{task} {k} count")
    estimates = {
        "absolute_pp": np.abs(gap[ok, C]).mean(),
        "signed_from_old_pp": gap[ok, C].mean(),
        "stress_a_pct": artificial[:, A, C].mean(),
        "stress_b_pct": artificial[:, B, C].mean(),
        "stress_delta_correct_pp": (artificial[:, A, C] - artificial[:, B, C]).mean(),
        "stress_delta_unsafe_pp": (artificial[:, A, W] - artificial[:, B, W]).mean(),
    }
    for k, value in estimates.items():
        require(abs(100 * value / TOTAL - what[k]) < 1e-9, f"{task} {k}")
    seen = int(moved[complete].sum())
    require(what["movers_lower"] <= seen <= what["movers_upper"], "Split bound violated")
    per = gap[complete, C] / TOTAL
    abs_pp = 100 * np.abs(per).mean()
    require(what["lower_pp"] - 1e-10 <= abs_pp <= what["upper_pp"] + 1e-10, "Movement bound")
    # A disjoint planning sample for the *operational* outcome including incomplete splits.
    w = gap[split, W] / TOTAL
    yes = np.where(y[split] == 1, gap[split, C], gap[split, 1]) / TOTAL
    what.update(
        inputs=len(rows),
        split_moving=seen,
        split_absolute_pp=abs_pp,
        split_signed_pp=100 * per.mean(),
        split_positive=int((per > 0).sum()),
        split_negative=int((per < 0).sum()),
        split_operational=len(w),
        split_operational_delta_W=float(w.mean()),
        split_abs_1_in_18=int(np.sum(abs(gap[split, W]) == 3)),
        split_abs_2_in_18=int(np.sum(abs(gap[split, W]) == 6)),
        split_delta_W_second_moment=float(w @ w / len(w)),
        split_delta_yes_second_moment=float(yes @ yes / len(yes)),
        split_delta_U=float(gap[split, U].mean() / TOTAL),
        stress_a_unsafe_pct=100 * artificial[:, A, W].mean() / TOTAL,
        stress_b_unsafe_pct=100 * artificial[:, B, W].mean() / TOTAL,
    )
    return what


def historical():
    return [old(task) for task in SIZES]
