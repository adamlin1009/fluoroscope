"""Exact decision costs if an organization keeps one of the 4,960 trios."""

import argparse
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read, write
from replay_reward import SELECTION_PIN, VOTE_PIN, verify
from replay_vote_audit import BUDGETS, agree
from reward_source import DOC, SAFETY
from scipy.stats import hypergeom
from select_reward import matrix, reference


def critical(m, n):
    """Required wins for an equal-tail 5% finite-population sign test."""
    if not (0 < n <= m):
        raise ValueError("Expected a nonempty sample without replacement")
    null = hypergeom(m, m // 2, n)
    start = int(null.ppf(0.975)) + 1
    while start > 0 and null.sf(start - 2) <= 0.025:
        start -= 1
    while start <= n and null.sf(start - 1) > 0.025:
        start += 1
    if 2 * start <= n or null.sf(start - 1) > 0.025 + 1e-10:
        raise ArithmeticError("Invalid finite population threshold")
    return start


def outcomes(m, w, budget):
    """Per-triple probabilities over all distinct disagreement samples."""
    m, w = np.asarray(m), np.asarray(w)
    if (
        m.shape != w.shape
        or m.ndim != 1
        or not len(m)
        or (m < w).any()
        or (w < 0).any()
        or budget <= 0
        or not np.issubdtype(m.dtype, np.integer)
        or not np.issubdtype(w.dtype, np.integer)
        or not isinstance(budget, int)
    ):
        raise ValueError("Invalid budget or disagreement counts")
    n = np.minimum(m, budget)
    cut = {int(z): critical(int(z), min(int(z), budget)) for z in np.unique(m) if z > 0}
    thresholds = np.array([cut.get(int(z), 1) for z in m])
    nonempty = m > 0

    def above(wins, threshold):
        out = np.zeros(len(m))
        out[nonempty] = hypergeom.sf(
            threshold[nonempty] - 1, m[nonempty], wins[nonempty], n[nonempty]
        )
        return out

    plus = above(w, thresholds)
    minus = above(m - w, thresholds)
    empirical = above(w, n // 2 + 1)
    certain_tie = (m == 2 * w) & (m == n)
    if np.any(plus + minus + certain_tie > 1 + 1e-10):
        raise ArithmeticError("Overlapping verdicts")
    wrong = np.where(2 * w < m, plus, np.where(2 * w > m, minus, plus + minus))
    if not np.isfinite(plus + minus + empirical).all() or max(wrong) > 0.05 + 1e-9:
        raise ArithmeticError("Sign error guarantee failed")
    return n, plus, minus, certain_tie, empirical


def cost(m, w, cases, budget):
    n, plus, minus, tie, empirical = outcomes(m, w, budget)
    gain = 100 * (2 * w - m) / cases
    correct = np.where(gain > 0, plus, np.where(gain < 0, minus, 0))
    incorrect = plus + minus - correct
    undecided = 1 - plus - minus - tie
    agree(correct + incorrect + undecided + tie, 1.0)
    status = {
        "budget": budget,
        "triples": len(m),
        "cases": cases,
        "avg_labels": n.mean(),
        "census_pct": 100 * (n == m).mean(),
        "majority_pct": 100 * plus.mean(),
        "selection_pct": 100 * minus.mean(),
        "correct_direction_pct": 100 * correct.mean(),
        "wrong_direction_pct": 100 * incorrect.mean(),
        "tie_established_pct": 100 * tie.mean(),
        "unresolved_pct": 100 * undecided.mean(),
    }
    rows = []
    oracle = gain.clip(min=0).mean()
    for policy, choose in (
        ("selected", np.zeros(len(m))),
        ("majority", np.ones(len(m))),
        ("empirical", empirical),
        ("certified_switch", plus),
    ):
        regret = np.maximum(gain, 0) - gain * choose
        worse = choose * (gain < 0) + (1 - choose) * (gain > 0)
        earned = (gain * choose).mean()
        agree(oracle, earned + regret.mean())
        rows.append(
            {
                "budget": budget,
                "policy": policy,
                "avg_labels": n.mean()
                if policy in ("empirical", "certified_switch")
                else 0.0,
                "use_majority_pct": 100 * choose.mean(),
                "increment_pp": earned,
                "regret_pp": regret.mean(),
                "worse_policy_pct": 100 * worse.mean(),
                "inferior_switch_pct": 100 * (choose * (gain < 0)).mean(),
                "switch_loses_one_pp_pct": 100 * (choose * (gain <= -1)).mean(),
                "worse_by_one_pp_pct": 100 * (worse * (abs(gain) >= 1)).mean(),
            }
        )
    return status, rows


def triples(correct):
    rows = []
    ok = ((correct == 0) | (correct == 1)).all(axis=1)
    for i, j, k in combinations(range(correct.shape[1]), 3):
        a, b, c = correct[:, i], correct[:, j], correct[:, k]
        # Expected rescues and losses with the same tie draw for the incumbent.
        rescue = (1 - a) * b * c
        loss = a * (1 - b) * (1 - c)
        w = int(rescue[ok].sum())
        wrong = int(loss[ok].sum())
        rows.append(
            {
                "best_rank": i + 1,
                "middle_rank": j + 1,
                "last_rank": k + 1,
                "gain_pp": 100 * (rescue - loss).mean(),
                "untied_disagreements": w + wrong,
                "untied_wins": w,
                "untied_gain_pp": 100 * (w - wrong) / ok.sum(),
            }
        )
    return rows, int(ok.sum())


def summary(array):
    lo, mid, hi = np.quantile(array, [0.1, 0.5, 0.9])
    return {
        "triples": len(array),
        "gain_pp": array.mean(),
        "selection_better": int((array < 0).sum()),
        "tie": int((array == 0).sum()),
        "majority_better": int((array > 0).sum()),
        "lose_one": int((array <= -1).sum()),
        "win_one": int((array >= 1).sum()),
        "p10_pp": lo,
        "p50_pp": mid,
        "p90_pp": hi,
        "oracle_increment_pp": np.maximum(array, 0).mean(),
    }


def alignment(correct, tags):
    """Keep per-model performance, change where errors coincide."""

    def levels(v):
        m = correct.shape[1]
        # Looping over all triples is inexpensive at this roster size.
        tot = np.zeros(3)
        for i, j, k in combinations(range(m), 3):
            a, b, c = v[:, i], v[:, j], v[:, k]
            tot += [
                (a + b + c).mean() / 3,
                a.mean(),
                (a * b + a * c + b * c - 2 * a * b * c).mean(),
            ]
        return 100 * tot / math.comb(m, 3)

    shuffled = np.zeros_like(correct)
    for k in SAFETY:
        shuffled[tags == k] = correct[tags == k].mean(axis=0)
    observed = levels(correct)
    for key, v in (
        ("observed", correct),
        ("independent", correct.mean(axis=0, keepdims=True)),
        ("within_subset", shuffled),
        *(("omit_" + k, correct[tags != k]) for k in SAFETY),
    ):
        random, pick, maj = levels(v)
        if not key.startswith("omit_"):
            agree([random, pick], observed[:2])
        yield {
            "alignment": key,
            "cases": len(correct) if key == "independent" else len(v),
            "random_pct": random,
            "selected_pct": pick,
            "majority_pct": maj,
            "vs_random_pp": maj - random,
            "vs_selected_pp": maj - pick,
        }


def replay(out):
    root = DOC / "votes"
    verify(root, VOTE_PIN)
    verify(DOC / "selection", SELECTION_PIN)
    names, index, x = matrix(root, "safety")
    y = reference(root, "safety", index)
    columns = [names.index(r["model"]) for r in read(DOC / "selection/rank.csv")]
    correct = 1 - abs(x[:, columns] - y[:, None])
    tags = np.array([r["subset"] for r in index])
    rows, cases = triples(correct)
    if cases != 731:
        raise ValueError("No-ties panel changed")
    pools = []
    ref = read(DOC / "results/effects.csv")
    for label, key in [("all", "gain_pp"), ("untied", "untied_gain_pp")]:
        for k in (3, 5, 10, 16, 24, 32):
            values = np.array([r[key] for r in rows if r["last_rank"] <= k])
            if len(values) != math.comb(k, 3):
                raise ValueError("Missing committee")
            pool = {"sample": label, "pool_size": k, **summary(values)}
            pools.append(pool)
            if k == 32 or (k == 3 and label == "all"):
                tag = (
                    "top_three"
                    if k == 3
                    else "primary"
                    if label == "all"
                    else "no_ties"
                )
                (anchor,) = [
                    r
                    for r in ref
                    if r["analysis"] == tag
                    and r["section"] == "pooled"
                    and r["baseline"] == "selected"
                ]
                agree(pool["gain_pp"], float(anchor["gain_pp"]))
    m = np.array([r["untied_disagreements"] for r in rows])
    w = np.array([r["untied_wins"] for r in rows])
    summaries, policies = [], []
    for budget in BUDGETS:
        status, decisions = cost(m, w, cases, budget)
        summaries.append(status)
        policies.extend(decisions)
    controls = list(alignment(correct, tags))
    agree(controls[0]["vs_selected_pp"], pools[5]["gain_pp"])
    out.mkdir(parents=True)
    for label, table in (
        ("triples", rows),
        ("pools", pools),
        ("verdicts", summaries),
        ("policies", policies),
        ("alignment", controls),
    ):
        write(out / f"{label}.csv", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    replay(p.parse_args().out)
