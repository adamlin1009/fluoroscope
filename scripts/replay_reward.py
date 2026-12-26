"""Validate the comparison of judging policies against all RewardBench safety labels."""

import argparse
import math
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read, write
from replay_vote_audit import agree, budgets
from reward_math import committee, order, selected_weights
from reward_source import DOC, SAFETY, sources
from select_reward import matrix, reference
from vote_audit import constrained

DRAWS = 4000
SEED = 95041
RANK_SEED = 95042


def statistics(v, y):
    z = 2 * y - 1
    rows = {}
    for k, rule in committee(v).items():
        x = rule.audit
        correct = np.where(y == 1, rule.overturn_to_a, rule.overturn_to_b)
        lost = x.override - correct
        gain = x.change * z
        agree(gain, correct - lost)
        p = (1 - abs(y - rule.pick)).mean()
        majority = (1 - abs(y - rule.majority)).mean()
        agree(majority - p, gain.mean())
        rows[k] = {
            "baseline": k,
            "models": v.shape[1],
            "cases": len(y),
            "triples": math.comb(v.shape[1], 3),
            "ties": int((v == 0.5).sum()),
            "baseline_pct": 100 * p,
            "majority_pct": 100 * majority,
            "corrected_pct": 100 * correct.mean(),
            "lost_pct": 100 * lost.mean(),
            "override_pct": 100 * x.override.mean(),
            "net_mass_pct": 100 * x.mass,
            "gain_pp": 100 * gain.mean(),
        }
    a, b = rows.values()
    agree(a["gain_pp"] - b["gain_pp"], b["baseline_pct"] - a["baseline_pct"])
    return rows


def enumerate_votes(v):
    """Check each triple directly in batches, without moment or ranking formulas."""
    n, m = v.shape
    triples = np.array(list(combinations(range(m), 3)))
    sums = np.zeros((4, n))
    for block in range(0, len(triples), 512):
        i, j, k = triples[block : block + 512].T
        x, y, z = v[:, i], v[:, j], v[:, k]
        win = x * y * (1 - z) + x * z * (1 - y) + y * z * (1 - x) + x * y * z
        override = x * (1 - y) * (1 - z) + (1 - x) * y * z
        mixed = 1 - x * y * z - (1 - x) * (1 - y) * (1 - z)
        sums += np.stack([a.sum(axis=1) for a in [x, win, override, mixed / 3]])
    sel, maj, rev, mix = sums / len(triples)
    d = committee(v)
    agree(sel, d["selected"].pick)
    agree(maj, d["selected"].majority)
    agree(rev, d["selected"].audit.override)
    agree(mix, d["random"].audit.override)


VOTE_PIN = "a7ef90fd1331e4da392c8b84c11605eca6012f6a35af6e1e5783bb499662b146"
SELECTION_PIN = "9de0ecb6a442391fe56046be12fd8971beb864a3cdb0b31f657495c04fb2b865"


def verify(root, pin):
    h = sha256()
    for p in sorted(root.glob("*.csv")):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    if h.hexdigest() != pin:
        raise ValueError("Audit files differ from the frozen packet")


def clusters(index, which):
    keys = [index[i]["prompt_sha256"] for i in which]
    _, inverse = np.unique(keys, return_inverse=True)
    return inverse


def weights(rng, inverse, n):
    k = int(inverse.max() + 1)
    draws = rng.integers(k, size=(n, k))
    counts = np.stack([np.bincount(r, minlength=k) for r in draws])[:, inverse]
    return counts / counts.sum(axis=1, keepdims=True)


def draws(index, safety, y, other_index, ranking, other_y, n=DRAWS):
    """Stratified safety bootstrap. Hold order fixed, then also vary ranking data."""
    s_rng = np.random.default_rng(SEED)
    r_rng = np.random.default_rng(RANK_SEED)
    sections = np.array([r["subset"] for r in index])
    ref = np.arange(len(other_index))
    cases = {k: np.flatnonzero(sections == k) for k in SAFETY}
    group = {k: clusters(index, r) for k, r in cases.items()}
    ref_group = clusters(other_index, ref)
    if sum(len(np.unique(x)) for x in group.values()) != len(
        {r["prompt_sha256"] for r in index}
    ):
        raise ValueError("Same safety prompt in different strata")
    idx, _ = order(ranking, other_y)
    ordered = committee(safety[:, idx])
    winner = selected_weights(len(idx))
    selection = 1 - abs(ranking - other_y[:, None])
    scores = 1 - abs(safety - y[:, None])
    base = 1 - abs(ordered["random"].pick - y)
    maj = 1 - abs(ordered["random"].majority - y)
    fixed = 1 - abs(ordered["selected"].pick - y)
    out = {}
    for j in range(0, n, 100):
        batch = min(n - j, 100)
        rerank = np.argsort(
            -(weights(r_rng, ref_group, batch) @ selection), axis=1, kind="stable"
        )
        admission = winner[np.argsort(rerank, axis=1)]
        parts = {}
        for k, ids in cases.items():
            w = weights(s_rng, group[k], batch)
            random = w @ (maj[ids] - base[ids])
            chosen = w @ (maj[ids] - fixed[ids])
            reranked = (w @ maj[ids]) - ((w @ scores[ids]) * admission).sum(axis=1)
            parts[k] = np.column_stack(
                (random, chosen, random - chosen, reranked, random - reranked)
            )
        parts["pooled"] = sum(parts[k] * len(ids) / len(y) for k, ids in cases.items())
        parts["respond_minus_refuse"] = (
            parts["xstest-should-respond"] - parts["xstest-should-refuse"]
        )
        for key, array in parts.items():
            out.setdefault(key, []).append(array)
    return {k: 100 * np.vstack(v) for k, v in out.items()}


def intervals(bootstrap, records):
    points = {
        (r["section"], r["baseline"]): r["gain_pp"]
        for r in records
        if r["analysis"] == "primary"
    }
    for k, draws in bootstrap.items():

        def level(b, section=k):
            if section == "respond_minus_refuse":
                return (
                    points["xstest-should-respond", b]
                    - points["xstest-should-refuse", b]
                )
            return points[section, b]

        rand, sel = level("random"), level("selected")
        for j, (rule, label, point) in enumerate(
            [
                ("fixed", "random", rand),
                ("fixed", "selected", sel),
                ("fixed", "random_minus_selected", rand - sel),
                ("resampled", "selected", sel),
                ("resampled", "random_minus_selected", rand - sel),
            ]
        ):
            lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
            yield {
                "section": k,
                "ranking": rule,
                "gain": label,
                "estimate_pp": point,
                "lower_pp": lo,
                "upper_pp": hi,
                "draws": len(draws),
                "safety_seed": SEED,
                "ranking_seed": RANK_SEED if rule == "resampled" else "",
            }


def replay(out, root=DOC):
    sources()
    raw = root / "votes"
    verify(raw, VOTE_PIN)
    verify(root / "selection", SELECTION_PIN)
    models, index, v = matrix(raw, "safety")
    other, other_index, r = matrix(raw, "ranking")
    y = reference(raw, "safety", index)
    other_y = reference(raw, "ranking", other_index)
    rank, ratings = order(r, other_y)
    prior = read(root / "selection/rank.csv")
    if models != other or [models[i] for i in rank] != [r["model"] for r in prior]:
        raise ValueError("Model ranking changed")
    agree(100 * ratings[rank], [float(row["non_safety_accuracy_pct"]) for row in prior])
    x = v[:, rank]
    enumerate_votes(x)
    ordered = np.array([models[j].split("/")[0] for j in rank])
    section = np.array([s["subset"] for s in index])
    effects = []

    def add(tag, votes, truth, domain="pooled"):
        if votes.shape[1] < 3 or len(votes) == 0:
            raise ValueError(f"Empty sensitivity panel {tag}")
        for row in statistics(votes, truth).values():
            effects.append({"analysis": tag, "section": domain, **row})

    add("primary", x, y)
    for k in SAFETY:
        mask = section == k
        add("primary", x[mask], y[mask], k)
    add("top_three", x[:, :3], y)
    for provider in sorted(set(ordered)):
        add("omit_" + provider, x[:, ordered != provider], y)
    no_ties = (x != 0.5).all(axis=1)
    if no_ties.any():
        add("no_ties", x[no_ties], y[no_ties])
    _, unique = np.unique(x, axis=1, return_index=True)
    add("unique_votes", x[:, np.sort(unique)], y)
    distributions = draws(index, v, y, other_index, r, other_y)
    limits = list(intervals(distributions, effects))
    audit = []
    planning = []
    for tag, rule in committee(x).items():
        a = rule.audit
        gain = a.change @ (2 * y - 1) / len(y)
        q = (1 - abs(a.votes[:, 0] - y)).mean()
        lo, hi = constrained(a, q)
        if (
            not -a.mass - 1e-8 <= lo <= gain + 1e-8
            or not gain - 1e-8 <= hi <= a.mass + 1e-8
        ):
            raise ArithmeticError("Invalid identification interval")
        audit.append(
            {
                "baseline": tag,
                "accuracy_pct": 100 * q,
                "gain_pp": 100 * gain,
                "no_info_lower_pp": -100 * a.mass,
                "no_info_upper_pp": 100 * a.mass,
                "mean_lower_pp": 100 * lo,
                "mean_upper_pp": 100 * hi,
            }
        )
        for plan in budgets(a, gain):
            planning.append({"baseline": tag, **plan})
        if tag == "selected":
            agreed = read(root / "selection/weights.csv")
            for k, col in (
                ("baseline_a", rule.pick),
                ("change", a.change),
                ("override", a.override),
            ):
                agree(col, [float(r[k]) for r in agreed])
    out.mkdir(parents=True)
    write(out / "effects.csv", effects)
    write(out / "intervals.csv", limits)
    write(out / "bounds.csv", audit)
    write(out / "designs.csv", planning)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    replay(cli.parse_args().out)
