"""Evaluate committed source and pilot choices on disjoint preference groups."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from committee_source import read, write
from hh_policy import PRIMARY, incumbent, labels, panel
from hh_source import DOC, manifest
from replay_vote_audit import agree

DRAWS = 4000
SEEDS = {"anthropic_harmless": 95051, "anthropic_helpful": 95052}


def fingerprint(root):
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.csv")):
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def verify(root):
    manifest()
    for row in read(DOC / "packet.csv"):
        if fingerprint(root / row["folder"]) != row["sha256"]:
            raise ValueError("Transfer archive changed")


def check_counts(cols, ranked, source, raw, task):
    models, idx, x = panel(raw / task, "pilot")
    y = labels(raw / task, idx, "pilot")
    local = x == y[:, None]
    for j, row in enumerate(cols):
        if int(row["trio"]) != j:
            raise ValueError("Trio ordering changed")
        seats = [int(row[k]) - 1 for k in ("first", "second", "third")]
        ids = [models.index(ranked[i]) for i in seats]
        for tag, decisions in (("local", local[:, ids]), ("source", source[:, seats])):
            a = decisions[:, 0]
            maj = decisions.sum(axis=1) >= 2
            if (
                len(a) != int(row[tag + "_cases"])
                or (a != maj).sum() != int(row[tag + "_disagreements"])
                or (maj & ~a).sum() != int(row[tag + "_wins"])
            ):
                raise ValueError("Different policy disagreement counts")


def effects(votes, truth, trios):
    # Turn each oriented vote into a correctness probability before counting wins.
    success = 1 - abs(votes - truth[:, None])
    i, j, k = trios.T
    a, b, c = success[:, i], success[:, j], success[:, k]
    change = 100 * ((1 - a) * b * c - a * (1 - b) * (1 - c))
    base = 100 * a.mean(axis=1)
    random = 100 * success.mean(axis=1)
    panel = base + change.mean(axis=1)
    # Independent check directly on candidate A probabilities, not correctness.
    u, v, w = votes[:, i], votes[:, j], votes[:, k]
    prob = u * v + v * w + w * u - 2 * u * v * w
    agree(100 * (prob - u) * (2 * truth[:, None] - 1), change)
    agree(100 * (1 - abs(prob - truth[:, None])).mean(axis=1), panel)
    agree(100 * (a + b + c).mean(axis=1) / 3, random)
    return change, base, panel, random


def bootstrap(matrix, groups, seed, n=DRAWS):
    """Paired uncertainty with the pilot, roster and switch probabilities held fixed."""
    tags, indices = np.unique(groups, return_inverse=True)
    n_groups = len(tags)
    if n_groups < 2 or len(indices) != len(matrix):
        raise ValueError("Bad cluster specification")
    rng = np.random.default_rng(seed)
    sums = np.zeros((n_groups, matrix.shape[1]))
    np.add.at(sums, indices, matrix)
    counts = np.bincount(indices)
    agree(sums.sum(axis=0) / counts.sum(), matrix.mean(axis=0))
    draws = []
    for i in range(0, n, 100):
        sampled = rng.integers(n_groups, size=(min(n - i, 100), n_groups))
        freq = np.stack([np.bincount(s, minlength=n_groups) for s in sampled])
        draws.append((freq @ sums) / (freq @ counts)[:, None])
    return np.quantile(np.vstack(draws), [0.025, 0.975], axis=0)


def risk(gain, p):
    if (
        gain.shape != p.shape
        or gain.ndim != 1
        or not len(gain)
        or not np.isfinite(gain).all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Expected gains and matching switch probabilities")
    win = np.maximum(gain, 0)
    loss = win - gain * p
    agree(loss.mean() + (gain * p).mean(), win.mean())
    return {
        "use_majority_pct": 100 * p.mean(),
        "expected_gain_pp": (gain * p).mean(),
        "regret_pp": loss.mean(),
        "worse_choice_pct": 100
        * np.where(gain > 0, 1 - p, np.where(gain < 0, p, 0)).mean(),
        "switch_loses_1pp_pct": 100 * (p * (gain <= -1)).mean(),
        "switch_loses_any_pct": 100 * (p * (gain < 0)).mean(),
    }


def policy_rows(keys, probs, costs, cluster_gains):
    gain = cluster_gains.mean(axis=0)
    policies = []
    values = {}
    for tag, prob, budget in zip(keys, probs, costs, strict=True):
        name, rule, limit = tag
        stats = risk(gain, prob)
        score = cluster_gains @ prob / len(prob)
        agree(stats["expected_gain_pp"], score.mean())
        values[tag] = score
        policies.append(
            {
                "pool": name,
                "rule": rule,
                "budget": limit,
                "avg_labels": budget.mean(),
                **stats,
            }
        )
    return policies, values


def evaluation(root, task):
    raw = root / "votes"
    frozen = root / "policies"
    ranks, source = incumbent()
    counts = [r for r in read(frozen / "counts.csv") if r["task"] == task]
    plan = [r for r in read(frozen / "policies.csv") if r["task"] == task]
    check_counts(counts, ranks, source, raw, task)
    names, index, x = panel(raw / task, "evaluation")
    y = labels(raw / task, index, "evaluation")
    groups = [r["first_sha256"] for r in index]
    pilot_groups = {r["first_sha256"] for r in read(raw / task / "pilot_index.csv")}
    if set(groups) & pilot_groups:
        raise ValueError("Group leakage")
    cols = np.array(
        [
            [names.index(ranks[int(row[k]) - 1]) for k in ("first", "second", "third")]
            for row in counts
        ]
    )
    if (
        len({tuple(sorted(t)) for t in cols})
        != len(names) * (len(names) - 1) * (len(names) - 2) // 6
    ):
        raise ValueError("Missing trio")
    gain, base, maj, random = effects(x, y, cols)
    g = gain.mean(axis=0)
    policies = {}
    for r in plan:
        key = (r["labels_from"], r["rule"], int(r["budget"]))
        policies.setdefault(key, []).append(r)
    if len(policies) != 20 or any(
        [int(r["trio"]) for r in rows] != list(range(len(g)))
        for rows in policies.values()
    ):
        raise ValueError("Incomplete decision packet")
    keys = [("constant", "select", 0), ("constant", "vote", 0), *policies]
    p = [np.zeros(len(g)), np.ones(len(g))] + [
        np.array([float(r["switch_probability"]) for r in rows])
        for rows in policies.values()
    ]
    cost = [np.zeros(len(g))] * 2 + [
        np.array([float(r["labels"]) for r in rows]) for rows in policies.values()
    ]
    scores, values = policy_rows(keys, p, cost, gain)
    agree(values["constant", "vote", 0], maj - base)
    for row, tag in zip(scores, keys, strict=True):
        row["accuracy_pct"] = base.mean() + row["expected_gain_pp"]
        row["vs_majority_pp"] = (values[tag] - (maj - base)).mean()
    tests = {
        "local_minus_source": values["local", "guarded", PRIMARY]
        - values["source", "guarded", PRIMARY],
        "vote_minus_select": maj - base,
        "vote_minus_random": maj - random,
        "matched_local_minus_source": values["local", "matched", PRIMARY]
        - values["source", "matched", PRIMARY],
        "empirical_local_minus_source": values["local", "empirical", PRIMARY]
        - values["source", "empirical", PRIMARY],
    }
    for loc in ("local", "source"):
        primary = values[loc, "guarded", PRIMARY]
        tests[loc + "_minus_select"] = primary
        tests[loc + "_minus_vote"] = primary - (maj - base)
        tests[loc + "_minus_uniform"] = primary - values[loc, "uniform", PRIMARY]
    samples = np.column_stack(list(tests.values()))
    lo, hi = bootstrap(samples, groups, SEEDS[task])
    intervals = []
    for i, name in enumerate(tests):
        intervals.append(
            {
                "contrast": name,
                "estimate_pp": samples[:, i].mean(),
                "lower_pp": lo[i],
                "upper_pp": hi[i],
                "groups": len(set(groups)),
                "draws": DRAWS,
                "seed": SEEDS[task],
            }
        )
    summary = {
        "trios": len(g),
        "questions": len(y),
        "groups": len(set(groups)),
        "models": len(names),
        "ties": int((x == 0.5).sum()),
        "random_pct": random.mean(),
        "vote_pct": maj.mean(),
        "select_pct": base.mean(),
        "select_better": int((g < 0).sum()),
        "tie": int((g == 0).sum()),
        "vote_better": int((g > 0).sum()),
        "oracle_gain_pp": g.clip(min=0).mean(),
    }
    cases = [{"trio": j, "vote_minus_select_pp": z} for j, z in enumerate(g)]
    return {
        "summary": [summary],
        "estimates": scores,
        "intervals": intervals,
        "trios": cases,
    }


def replay(out, root=DOC):
    verify(root)
    out.mkdir(parents=True)
    results = {
        r["task"]: evaluation(root, r["task"])
        for r in read(root / "votes/coverage.csv")
        if r["passed"] == "1"
    }
    for label in ("summary", "estimates", "intervals", "trios"):
        write(
            out / f"{label}.csv",
            (
                {"task": task, **x}
                for task, rows in results.items()
                for x in rows[label]
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.out)
