"""Hindsight ceilings for all shared local vote-count rules on the finite archive."""

import argparse
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read, write
from mono_evaluate import decompose, packet, paired_votes, source
from mono_fit import DRAWS, SEED, load
from mono_rules import GROUPS, MONOTONE, counts, design, indicators, patterns, samples
from mono_source import DOC
from replay_vote_audit import agree

CAP = 25


def cell(n, w):
    return n * (n + 1) // 2 + w


def distribution(total, size, wins, budget=CAP):
    """Joint probability of every possible pattern size and number of wins."""
    if not 0 <= wins <= size <= total or not 0 <= budget <= total:
        raise ValueError("Invalid audit population")
    weight = np.zeros(cell(budget + 1, 0))
    denom = math.comb(total, budget)
    for n in range(max(0, budget - total + size), min(size, budget) + 1):
        other = math.comb(total - size, budget - n)
        for w in range(max(0, n - size + wins), min(n, wins) + 1):
            weight[cell(n, w)] = (
                other * math.comb(wins, w) * math.comb(size - wins, n - w) / denom
            )
    if abs(weight.sum() - 1) > 1e-12:
        raise ArithmeticError("Local draw probabilities do not sum to one")
    return weight


def weights(pat, sign, j):
    size = np.bincount(pat, minlength=15)
    win = np.bincount(pat[sign == 1], minlength=15)
    exact = np.stack(
        [distribution(len(pat), int(m), int(w)) for m, w in zip(size, win, strict=True)]
    )
    ids = samples(len(pat), 100, DRAWS, np.random.default_rng([SEED, j]))[:, :CAP]
    ns = counts(pat, np.ones_like(sign), ids).astype(int)
    ws = (ns + counts(pat, sign, ids).astype(int)) // 2
    idx = cell(ns, ws)
    sim = (
        np.stack([np.bincount(values, minlength=exact.shape[1]) for values in idx.T])
        / DRAWS
    )
    return np.stack([exact, sim]), ns, ws


def histograms(portfolio):
    judges = [(i,) for i in range(portfolio)] + list(combinations(range(portfolio), 2))
    return {
        "counts": [()],
        "counts_size": [(1,), (2,)],
        "counts_seats": list(GROUPS),
        "counts_members": judges,
    }


def feature(team, pattern):
    return {
        "counts": (),
        "counts_size": (len(pattern),),
        "counts_seats": pattern,
        "counts_members": tuple(team[i] for i in pattern),
    }


def limit(gains):
    """Maximum over a shared accept probability in [0,1] for each feature."""
    if gains.ndim != 3:
        raise ValueError("Expected design by pattern class by local observation")
    return np.maximum(gains, 0).sum(axis=(1, 2))


def selection(ns, ws, mask, prob, gain):
    choose = indicators(mask)
    rows = {}
    for size, members in (("one", slice(0, 5)), ("two", slice(5, 15))):
        for labels, count in (("one", ns == 1), ("several", ns > 1)):
            close = count & (2 * ws - ns == 1)
            for name, accept in (("accepted", choose), ("rejected", ~choose)):
                f = (close & accept).mean(axis=0)[members]
                mass = f @ prob[members]
                delta = f @ gain[members]
                rows[size, labels, name] = np.array([mass, (mass + delta) / 2, delta])
    return rows


def run(raw, out):
    masks = packet(raw, only=25)[25]
    idx, rank, v, y, _, teams, _ = source()
    _, _, pv, ref = load(DOC / "votes", "pilot")
    t = len(teams)
    signed = pv[:, :, 1] - pv[:, :, 0]
    x = paired_votes(v, y)
    features = histograms(len(rank))
    cells = [(n, w) for n in range(CAP + 1) for w in range(n + 1)]
    pick = np.array([2 * w > n for n, w in cells])
    value = {
        key: np.zeros((2, len(groups), len(cells))) for key, groups in features.items()
    }
    detail = defaultdict(lambda: np.zeros(3))
    base, oracle, sq, observed = 0, 0, 0, 0
    obs = np.zeros(2)
    for j, team in enumerate(teams):
        pat, sign = design(signed[:, team], 2 * ref - 1)
        q, ns, ws = weights(pat, sign, j)
        maj, g = decompose(x[:, :, team])
        gain = g.mean(axis=0)
        prob = np.bincount(patterns(x[:, :, team])[0].ravel(), minlength=16)[1:] * (
            100 / (3 * len(idx))
        )
        base += maj.mean() / t
        oracle += gain.clip(min=0).sum() / t
        sq += np.ptp(indicators(MONOTONE) @ gain) ** 2
        observed += (indicators(masks[j, 0]).mean(axis=0) @ gain) / t
        obs += (q @ pick @ gain) / t
        agree((q[1] @ pick), indicators(masks[j, 1]).mean(axis=0))
        for i, pattern in enumerate(GROUPS):
            for k, label in feature(team, pattern).items():
                value[k][:, features[k].index(label), :] += q[:, i, :] * gain[i] / t
        for name, r in selection(ns, ws, masks[j, 0], prob, gain).items():
            detail[name] += r / t
    refs = read(DOC / "results/crosscheck.csv")[0]
    agree(obs + base, [float(refs["exact"]), float(refs["unrestricted_mc"])])
    agree(oracle + base, float(read(DOC / "results/ceilings.csv")[-1]["agreement_pct"]))
    fitted = observed + base
    agree(
        fitted, np.mean([float(r["monotone"]) for r in read(DOC / "results/cases.csv")])
    )
    bounds = {k: limit(matrix) + base for k, matrix in value.items()}
    bounds["team_and_pattern"] = np.full(2, base + oracle)
    for kind in ("counts_seats", "counts_members"):
        order = np.stack(
            [
                obs + base,
                bounds["counts"],
                bounds["counts_size"],
                bounds[kind],
                bounds["team_and_pattern"],
            ]
        )
        if (np.diff(order, axis=0) < -1e-9).any():
            raise ArithmeticError("Nested ceiling failed")
    radius = math.sqrt(math.log(200) * sq / (2 * t * t * DRAWS))
    rows = []
    for question, (exact, sim) in bounds.items():
        rows.append(
            {
                "features": question,
                "exact_ceiling_pct": exact,
                "monte_carlo_ceiling_pct": sim,
                "monotone_mc_pct": fitted,
                "fitted_minus_exact_pp": fitted - exact,
                "mc_radius_99_pp": radius,
                "lower_gap_mc_only_pp": fitted - exact - radius,
                "fitted_minus_sample_ceiling_pp": fitted - sim,
            }
        )
    subset = []
    for group in ("one", "two", "either"):
        for labels in ("one", "several", "all"):
            for status in ("accepted", "rejected"):
                p, c, d = sum(
                    v
                    for (size, count, name), v in detail.items()
                    if name == status
                    and group in (size, "either")
                    and labels in (count, "all")
                )
                subset.append(
                    {
                        "minority_size": group,
                        "audit_labels_in_pattern": labels,
                        "monotone": status,
                        "eval_mass_pct": p,
                        "minority_agreement_pct": 100 * c / p if p > 1e-10 else "",
                        "minority_minus_majority_pp": d,
                    }
                )
    scores = {
        r["method"]: float(r["agreement_pct"]) for r in read(DOC / "support/scores.csv")
    }
    agree(
        sum(v[2] for v in detail.values()),
        scores["unrestricted"] - scores["margin_two"],
    )
    out.mkdir(parents=True)
    write(out / "limits.csv", rows)
    write(out / "one_vote.csv", subset)
    write(
        out / "weights.csv",
        (
            {
                "n": n,
                "wins": w,
                "exact_pp": value["counts"][0, 0, i],
                "sample_pp": value["counts"][1, 0, i],
                "exact_singleton_pp": value["counts_size"][0, 0, i],
                "exact_pair_pp": value["counts_size"][0, 1, i],
            }
            for i, (n, w) in enumerate(cells)
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("masks", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.masks, args.out)
