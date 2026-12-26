"""Evaluate the frozen five-judge rules on preferred-versus-distractor pairs."""

import argparse
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read, write
from hh_evaluate import DRAWS as BOOTSTRAPS
from hh_evaluate import bootstrap
from hh_evaluate import fingerprint as folder_fingerprint
from hh_policy import chance
from mono_fit import BUDGETS, DRAWS, METHODS, fingerprint, load
from mono_rules import IDENTITY, MONOTONE, SIX, indicators, patterns
from mono_source import DOC, DOMAINS, sources
from replay_vote_audit import agree

SEED = 96102
BLOCKS = 32
FIXED = ("majority", "ranked", "random", "normalized")
LABELS = (*METHODS, *FIXED)


def packet(raw, only=None):
    sources()
    for row in read(DOC / "packet.csv"):
        if folder_fingerprint(DOC / row["folder"]) != row["sha256"]:
            raise ValueError("Study packet changed")
    runs = read(DOC / "decisions/masks.csv")
    if [str(b) for b in BUDGETS] != [row["budget"] for row in runs]:
        raise ValueError("Unexpected budgets")
    maps = {}
    for b, row in zip(BUDGETS, runs, strict=True):
        if only is not None and b != only:
            continue
        mask = np.load(raw / f"{b}.npy", allow_pickle=False, mmap_mode="r")
        if (
            fingerprint(mask) != row["sha256"]
            or row["methods"].split() != list(METHODS)
            or mask.shape != (int(row["teams"]), len(METHODS), int(row["draws"]))
            or (mask > 32767).any()
        ):
            raise ValueError("Fitted decisions changed")
        maps[b] = mask
    return maps


def source():
    root = DOC / "votes"
    idx, rank, v, y = load(root, "evaluation")
    p, prior, _, _ = load(root, "pilot")
    if {r["group"] for r in idx} & {r["group"] for r in p} or prior != rank:
        raise ValueError("Split changed")
    score = read(root / "evaluation_scores.csv")
    if [(int(r["rank"]), r["id"]) for r in score] != [
        (k, r["id"]) for k in rank for r in idx
    ]:
        raise ValueError("Incorrect score keys")
    a = (
        np.array([[float(r[f"s{k}"]) for k in range(4)] for r in score])
        .reshape(len(rank), len(y), 4)
        .transpose(1, 0, 2)
    )
    if (
        not np.isfinite(a).all()
        or (np.diff(np.take_along_axis(a, v.argsort(axis=2), axis=2), axis=2) < 0).any()
    ):
        raise ValueError("Inconsistent scores")
    team = list(combinations(range(len(rank)), 5))
    plans = read(DOC / "decisions/teams.csv")
    for j, (t, r) in enumerate(zip(team, plans, strict=True)):
        if int(r["team"]) != j or [int(k) for k in r["ranks"].split()] != [
            rank[z] for z in t
        ]:
            raise ValueError("Roster mismatch")
    return idx, rank, v, y, a, team, plans


def normalize(a):
    centered = a - a.mean(axis=-1, keepdims=True)
    std = a.std(axis=-1, keepdims=True)
    return np.divide(centered, std, where=std != 0, out=np.zeros_like(centered))


def combined(z):
    """Higher standardized score wins, then earlier digest in the order."""
    score = z.mean(axis=1)
    order = np.argsort(-score, axis=1, kind="stable")
    return 3 - order.argsort(axis=1)


def paired_votes(v, y):
    """Signed comparison for the preferred candidate against its three rivals."""
    ix = np.arange(len(y))
    answer = v[ix, :, y]
    keep = np.arange(4) != y[:, None]
    others = v.transpose(0, 2, 1)[keep].reshape(len(y), 3, -1)
    out = np.sign(answer[:, None, :] - others)
    if not np.isin(out, [-1, 1]).all():
        raise ValueError("Ties not resolved")
    agree((out > 0).sum(axis=1), answer)
    return out


def decompose(x):
    """Per prompt majority and fifteen signed changes, in percentage points."""
    code, maj = patterns(x)
    n = len(x)
    offsets = (16 * np.arange(n, dtype=np.int32)[:, None] + code).ravel()
    g = np.bincount(offsets, weights=-maj.ravel(), minlength=16 * n).reshape(n, 16)[
        :, 1:
    ] * (100 / 3)
    base = (maj > 0).mean(axis=1) * 100
    agree(base[:, None] + g @ indicators(IDENTITY).T, (x > 0).mean(axis=1) * 100)
    return base, g


def probabilities(plan, cap=25):
    """Exact chance each unrestricted pattern is accepted, for uniform sampling."""
    total = int(plan["split"])
    size = list(map(int, plan["counts"].split()))
    wins = list(map(int, plan["wins"].split()))
    if total != sum(size) or len(size) != 15:
        raise ValueError("Invalid frame")
    n = min(cap, total)
    return np.array(
        [
            math.fsum(
                math.comb(m, k)
                * math.comb(total - m, n - k)
                / math.comb(total, n)
                * chance(m, w, k, "empirical")
                for k in range(min(m, n) + 1)
            )
            for m, w in zip(size, wins, strict=True)
        ]
    )


def estimates(row):
    return np.array([float(v) for v in row["pattern_counts"].split()]) / int(
        row["draws"]
    )


def checks(means):
    # All summaries use positive values when the more constrained rule wins.
    return np.column_stack([means[:, 0] - means[:, i] for i in range(1, len(LABELS))])


def intervals(values, groups, seed):
    vals = checks(values)
    lo, hi = bootstrap(vals, groups, seed)
    return [
        {
            "reference": name,
            "estimate_pp": vals[:, j].mean(),
            "lower_pp": lo[j],
            "upper_pp": hi[j],
            "groups": len(set(groups)),
            "draws": BOOTSTRAPS,
            "seed": seed,
        }
        for j, name in enumerate(LABELS[1:])
    ]


def run(raw, out):
    chosen = packet(raw)
    idx, rank, v, y, score, teams, plans = source()
    n, t = len(y), len(teams)
    groups = [r["group"] for r in idx]
    tasks = np.array([r["task"] for r in idx])
    ties = (np.diff(np.sort(score, axis=2), axis=2) == 0).any(axis=(1, 2))
    z = normalize(score)
    diffs = paired_votes(v, y)
    policy = {
        (int(r["team"]), r["budget"], r["method"]): r
        for r in read(DOC / "decisions/choices.csv")
    }
    team_rows = []
    expected = np.zeros((len(BUDGETS), t, len(LABELS)))
    scores = np.zeros((n, len(LABELS)))
    batches = np.zeros((BLOCKS, len(LABELS)))
    analytic = []
    accuracy = []
    for j, (team, plan) in enumerate(zip(teams, plans, strict=True)):
        base, g = decompose(diffs[:, :, team])
        avg = g.mean(axis=0)
        selected = combined(z[:, team])
        constants = np.column_stack(
            [
                base,
                100 * (diffs[:, :, team[0]] > 0).mean(axis=1),
                100 * (diffs[:, :, team] > 0).mean(axis=(1, 2)),
                100 * selected[np.arange(n), y] / 3,
            ]
        )
        exact = probabilities(plan)
        main = None
        for i, b in enumerate(BUDGETS):
            sampled = np.stack([estimates(policy[j, str(b), name]) for name in METHODS])
            if sampled.shape != (len(METHODS), 15):
                raise ValueError("Wrong policy shape")
            actual = indicators(chosen[b][j])
            agree(sampled, actual.mean(axis=1))
            expected[i, j] = np.r_[base.mean() + sampled @ avg, constants.mean(axis=0)]
            if b == 25:
                main = np.column_stack([base[:, None] + g @ sampled.T, constants])
                agree(main.mean(axis=0), expected[i, j])
                scores += main
                block = actual.reshape(len(METHODS), BLOCKS, DRAWS // BLOCKS, 15).mean(
                    axis=2
                )
                block_values = base.mean() + block @ avg
                batches[:, : len(METHODS)] += block_values.T
                batches[:, len(METHODS) :] += constants.mean(axis=0)
                analytic.append(base.mean() + exact @ avg)
                accuracy.append(
                    {
                        "team": j,
                        "ranks": plan["ranks"],
                        **{name: main[:, k].mean() for k, name in enumerate(LABELS)},
                        "unrestricted_exact": analytic[-1],
                        "oracle_unrestricted": base.mean() + avg.clip(min=0).sum(),
                        "oracle_monotone": base.mean()
                        + (indicators(MONOTONE) @ avg).max(),
                        "oracle_six": base.mean() + (indicators(SIX) @ avg).max(),
                    }
                )
        if main is None:
            raise ValueError("Missing evaluation")
    scores /= t
    batches /= t
    agree(batches.mean(axis=0), scores.mean(axis=0))
    main = expected[BUDGETS.index(25)]
    agree(main.mean(axis=0), scores.mean(axis=0))
    mc = checks(batches)
    deviation = main[:, 1].mean() - np.mean(analytic)
    se = batches[:, 1].std(ddof=1) / math.sqrt(BLOCKS)
    cross = {
        "unrestricted_mc": main[:, 1].mean(),
        "exact": np.mean(analytic),
        "mc_minus_exact_pp": deviation,
        "mc_se_pp": se,
        "blocks": BLOCKS,
        "ties": int(ties.sum()),
        "teams": t,
    }
    measures = intervals(scores, groups, SEED)
    for i, r in enumerate(measures):
        r["mc_se_pp"] = mc[:, i].std(ddof=1) / math.sqrt(BLOCKS)
    for i, b in enumerate(BUDGETS):
        for k, label in enumerate(LABELS):
            if label in FIXED and b != 25:
                continue
            a = expected[i, :, k]
            gap = a - main[:, LABELS.index("majority")]
            fields = (
                [policy[j, str(b), label] for j in range(t)] if label in METHODS else []
            )
            team_rows.append(
                {
                    "budget": b if fields else 0,
                    "method": label,
                    "accuracy_pct": a.mean(),
                    "vs_majority_pp": gap.mean(),
                    "avg_spend": np.mean([float(r["spent"]) for r in fields])
                    if fields
                    else 0,
                    "majority_rule_pct": 100
                    * np.mean(
                        [int(r["majority_draws"]) / int(r["draws"]) for r in fields]
                    )
                    if fields
                    else "",
                    "better_teams": int((gap > 1e-9).sum()),
                    "worse_teams": int((gap < -1e-9).sum()),
                }
            )
    breakdown = []

    def add(test, label, sub, rows, panels):
        breakdown.append(
            {
                "analysis": test,
                "group": label,
                "cases": rows,
                "teams": panels,
                **{
                    f"vs_{tag}": checks(sub)[:, q].mean()
                    for q, tag in enumerate(LABELS[1:])
                },
                **{f"{tag}_pct": sub[:, q].mean() for q, tag in enumerate(LABELS)},
            }
        )

    add("primary", "all", scores, n, t)
    add("no_ties", "all", scores[~ties], int((~ties).sum()), t)
    for tag in DOMAINS:
        for test, take in (("subset", tasks == tag), ("omit_subset", tasks != tag)):
            add(test, tag, scores[take], int(take.sum()), t)
    for k, r in enumerate(rank):
        keep = np.array([k not in team for team in teams])
        add("omit_rank", r, main[keep], n, int(keep.sum()))
    ceilings = [
        {"policy": k, "agreement_pct": np.mean([r[k] for r in accuracy])}
        for k in ("oracle_six", "oracle_monotone", "oracle_unrestricted")
    ]
    cases = [
        {
            "id": rec["id"],
            "task": rec["task"],
            "group": rec["group"],
            "tie": int(ties[j]),
            **{k: scores[j, i] for i, k in enumerate(LABELS)},
        }
        for j, rec in enumerate(idx)
    ]
    out.mkdir(parents=True)
    for name, rows in (
        ("summary", team_rows),
        ("intervals", measures),
        ("crosscheck", [cross]),
        ("sensitivity", breakdown),
        ("ceilings", ceilings),
        ("teams", accuracy),
        ("cases", cases),
    ):
        write(out / f"{name}.csv", rows)
    if abs(deviation) > max(1e-8, 7 * se):
        raise ArithmeticError("Large difference from analytic audit probability")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("masks", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.masks, a.out)
