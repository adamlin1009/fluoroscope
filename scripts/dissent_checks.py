"""Which additional exceptions help and which ones hurt? Paired decisions at 25."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write
from dissent_allocate import TASKS
from dissent_design import allocate
from dissent_evaluate import ceiling
from dissent_fit import fixed, mass
from dissent_resample import data
from dissent_source import DOC
from hh_policy import PRIMARY
from replay_vote_audit import agree
from scipy.stats import spearmanr


def paired(sizes, wins, draws, gain):
    """All attainable count vectors, with shared draws for the compared rules.

    For every main trio all draw counts are odd. An implementation with no
    tie integration is exact here. Reject any input where that changes.
    """
    if len(draws) != 3 or any(n % 2 != 1 for n in draws):
        raise ValueError("Requires three odd draw counts")
    scores = np.indices(tuple(n + 1 for n in draws)).reshape(3, -1).T
    weight = np.ones(len(scores))
    scale = int(np.prod(draws))
    for j, (m, w, n) in enumerate(zip(sizes, wins, draws, strict=True)):
        weight *= mass(m, w, n)[scores[:, j]]
        scores[:, j] = (2 * scores[:, j] - n) * (m * (scale // n))
    agree(weight.sum(), 1)
    plus = scores > 0
    best = np.argmax(scores, axis=1)
    keep = np.eye(3, dtype=bool)[best] & plus
    extra = plus & ~keep
    diff = extra @ gain
    more = extra.any(axis=1)
    actual = fixed(sizes, wins, draws)
    agree(weight @ plus, actual[0])
    agree(weight @ keep, actual[2])
    agree(weight @ diff, (actual[0] - actual[2]) @ gain)
    helps = weight @ (extra @ gain.clip(min=0))
    hurts = weight @ (extra @ gain.clip(max=0))
    agree(helps + hurts, weight @ diff)
    return {
        "identical_pct": 100 * weight[~more].sum(),
        "eight_better_pct": 100 * weight[diff > 1e-10].sum(),
        "eight_worse_pct": 100 * weight[diff < -1e-10].sum(),
        "different_tied_pct": 100 * weight[more & (abs(diff) <= 1e-10)].sum(),
        "extra_help_pp": helps,
        "extra_harm_pp": hurts,
        "difference_pp": weight @ diff,
        "extra_patterns": weight @ extra.sum(axis=1),
        "majority_under_four_pct": 100 * weight[~plus.any(axis=1)].sum(),
        "loss_at_least_one_pct": 100 * weight[diff <= -1 + 1e-10].sum(),
        "gain_at_least_one_pct": 100 * weight[diff >= 1 - 1e-10].sum(),
    }


def summarize(task):
    d = data(task)
    v = d["v"]
    n, t, _ = d["gain"].shape
    g = d["gain"].mean(axis=0)
    cases, trial, full = [], [], []
    for i in range(t):
        m = tuple(map(int, d["m"][:, i].sum(axis=0)))
        w = tuple(map(int, d["w"][:, i].sum(axis=0)))
        a = allocate(m, PRIMARY, "minimax")
        cases.append(paired(m, w, a, g[i]))
        trial.append(fixed(m, w, a))
        full.append(fixed(m, w, m))
    p = np.array(trial)
    census = np.array(full)
    pos, single, four, eight = ceiling(g)
    values = (p * g[:, None, :]).sum(axis=2)
    if not np.array_equal(p[:, 0, :], p[:, 1, :]):
        raise ArithmeticError("Tie convention matters")
    joint = {key: np.mean([r[key] for r in cases]) for key in cases[0]}
    agree(
        sum(
            joint[k]
            for k in (
                "identical_pct",
                "eight_better_pct",
                "eight_worse_pct",
                "different_tied_pct",
            )
        ),
        100,
    )
    agree(joint["difference_pp"], (values[:, 0] - values[:, 2]).mean())
    joint.update(
        {
            "expected_eight_better": int((values[:, 0] > values[:, 2] + 1e-10).sum()),
            "expected_eight_worse": int((values[:, 0] < values[:, 2] - 1e-10).sum()),
            "census_eight_gain_pp": (g * census[:, 0, :]).sum(axis=1).mean(),
            "census_four_gain_pp": (g * census[:, 2, :]).sum(axis=1).mean(),
            "oracle_eight_gain_pp": eight.mean(),
            "oracle_four_gain_pp": four.mean(),
            "oracle_single_gain_pp": single.mean(),
        }
    )
    exceptions = []
    for name, act in (
        ("eight", p[:, 0]),
        ("four", p[:, 2]),
        ("single", p[:, 3]),
        ("all_labels_eight", census[:, 0]),
        ("all_labels_four", census[:, 2]),
    ):
        wrong = (act * (-g).clip(min=0)).sum(axis=1)
        missed = ((1 - act) * g.clip(min=0)).sum(axis=1)
        actual = (act * g).sum(axis=1)
        agree(wrong + missed, eight - actual)
        exceptions.append(
            {
                "rule": name,
                "benefit_pp": actual.mean(),
                "wrong_exceptions_pp": wrong.mean(),
                "missed_exceptions_pp": missed.mean(),
                "loss_from_eight_oracle_pp": (wrong + missed).mean(),
            }
        )
    # Fixed comparisons for panels of different composition.
    names = d["names"]
    namespaces = [s.split("/")[0] for s in names]
    seats = d["seats"]
    choices = 100 * (1 - np.abs(v - d["z"][:, None])).mean(axis=0)
    ranking = read(DOC.parent / "reward/selection/rank.csv")
    prior = np.array(
        [float(ranking[d["order"].index(m)]["non_safety_accuracy_pct"]) for m in names]
    )
    coef = spearmanr(choices, prior).statistic
    individuals = [
        {
            "judge": name,
            "rank": d["order"].index(name) + 1,
            "non_safety_pct": prior[j],
            "evaluation_pct": choices[j],
            "spearman_panel": coef,
        }
        for j, name in enumerate(names)
    ]
    subsets = {
        ("all", "all"): np.ones(t, dtype=bool),
        ("restricted", "different_namespaces"): np.array(
            [len({namespaces[j] for j in ids}) == 3 for ids in seats]
        ),
        ("restricted", "top_half"): np.isin(
            seats, np.argsort(-prior, kind="stable")[: (len(names) + 1) // 2]
        ).all(axis=1),
        ("hindsight", "at_least_chance"): (choices[seats] >= 50).all(axis=1),
    }
    for j, name in enumerate(names):
        subsets["omit_one", name] = (seats != j).all(axis=1)
    for name in sorted(set(namespaces)):
        subsets["omit_namespace", name] = (np.array(namespaces)[seats] != name).all(
            axis=1
        )
    variants = []

    def add(family, label, selection, gains, items):
        if not selection.any():
            raise ValueError("Empty roster")
        partial = (p[selection] * gains[selection, None, :]).sum(axis=2)
        ext = ceiling(gains[selection])
        variants.append(
            {
                "family": family,
                "subset": label,
                "items": items,
                "trios": int(selection.sum()),
                "eight_minus_four": (partial[:, 0] - partial[:, 2]).mean(),
                "four_minus_single": (partial[:, 2] - partial[:, 3]).mean(),
                "four_minus_majority": partial[:, 2].mean(),
                "eight_minus_majority": partial[:, 0].mean(),
                "single_minus_majority": partial[:, 3].mean(),
                "headroom": (ext[3] - ext[2]).mean(),
                "multiple_better": int((ext[0] >= 2).sum()),
            }
        )

    for (family, label), selection in subsets.items():
        add(family, label, selection, g, n)
    all_rows = subsets["all", "all"]
    groups = [r["first_sha256"] for r in d["idx"]]
    _, codes, sizes = np.unique(groups, return_counts=True, return_inverse=True)
    wt = 1 / sizes[codes]
    add(
        "evaluation",
        "equal_group",
        all_rows,
        np.average(d["gain"], axis=0, weights=wt),
        n,
    )
    filters = {"no_ties": (v != 0.5).all(axis=1)}
    if task == "summarize":
        rows = [
            r
            for r in read(DOC / "provenance/repeats.csv")
            if r["split"] == "evaluation"
        ]
        if [r["id"] for r in rows] != [r["id"] for r in d["idx"]]:
            raise ValueError("Repeat flags do not align")
        filters["one_direction"] = np.array([r["conflict"] == "0" for r in rows])
        filters["singleton_pair"] = np.array([r["references"] == "1" for r in rows])
    for label, selection in filters.items():
        add(
            "evaluation",
            label,
            all_rows,
            d["gain"][selection].mean(axis=0),
            int(selection.sum()),
        )
    for i, row in enumerate(cases):
        row.update({"trio": i, "positive": pos[i]})
    return {
        "decisions": [joint],
        "samples": cases,
        "errors": exceptions,
        "robustness": variants,
        "judges": individuals,
    }


def run(out):
    tables = {task: summarize(task) for task in TASKS}
    out.mkdir(exist_ok=True, parents=True)
    for field in tables[TASKS[0]]:
        write(
            out / f"{field}.csv",
            ({"task": task, **r} for task, res in tables.items() for r in res[field]),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
