"""Compare decisions at the same expected rate of switching to a majority."""

import argparse
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from committee_source import read, write
from hh_evaluate import DRAWS, SEEDS, effects, verify
from hh_policy import chance, incumbent, labels, panel
from hh_source import DOC, SIZES
from replay_vote_audit import agree
from reward_source import DOC as REWARD
from select_reward import matrix, reference


def prioritize(keys, mass, jobs, prob, nteams):
    """Fill prob * nteams units of mass, randomizing uniformly at cutoff."""
    bins = defaultdict(list)
    for i, key in enumerate(keys):
        bins[key].append(i)
    remaining = prob * nteams
    out = np.zeros(nteams)
    for key in sorted(bins):
        group = bins[key]
        weight = math.fsum(mass[j] for j in group)
        if weight <= 0:
            continue
        fill = min(1.0, remaining / weight)
        for j in group:
            out[jobs[j]] += fill * mass[j]
        remaining -= weight * fill
        if remaining <= 1e-13:
            break
    agree(out.mean(), prob)
    if out.min() < -1e-10 or out.max() > 1 + 1e-10:
        raise ValueError("Invalid prioritization")
    return np.clip(out, 0.0, 1.0)


def strongest(counts, rate):
    keys, mass, jobs = [], [], []
    for j, (m, w, n) in enumerate(counts):
        total = math.comb(m, n)
        tail = 0
        for k in range(n, -1, -1):
            tail += math.comb(m // 2, k) * math.comb(m - m // 2, n - k)
            freq = math.comb(w, k) * math.comb(m - w, n - k)
            if freq > 0:
                keys.append(Fraction(tail, total))
                mass.append(freq / total)
                jobs.append(j)
    return prioritize(keys, mass, jobs, rate, len(counts))


def rank_switch(gain, rate):
    n = len(gain)
    return prioritize(-np.asarray(gain), [1] * n, list(range(n)), rate, n)


def data(task):
    roster, source = incumbent()
    rows = [r for r in read(DOC / "policies/counts.csv") if r["task"] == task]
    ids = np.array(
        [[int(r[k]) - 1 for k in ("first", "second", "third")] for r in rows]
    )
    raw = DOC / "votes" / task
    names, items, x = panel(raw, "evaluation")
    y = labels(raw, items, "evaluation")
    cols = np.array([[names.index(roster[j]) for j in trio] for trio in ids])
    gain, base, maj, random = effects(x, y, cols)
    agree(
        gain.mean(axis=0),
        [
            float(r["vote_minus_select_pp"])
            for r in read(DOC / "results/trios.csv")
            if r["task"] == task
        ],
    )
    train = REWARD / "votes"
    m, indices, r = matrix(train, "ranking")
    truth = reference(train, "ranking", indices)
    # The proxy archive also contains 19 judges missing from the target.
    shared = r[:, [m.index(name) for name in names]]
    proxy = effects(shared, truth, cols)[0].mean(axis=0)
    return {
        "source": source,
        "plan": rows,
        "source_cols": ids,
        "target_cols": cols,
        "items": items,
        "x": x,
        "truth": y,
        "names": names,
        "gain": gain,
        "base": base,
        "majority": maj,
        "random": random,
        "proxy": proxy,
    }


def probs(counts, rule):
    return np.array([chance(m, w, n, rule) for m, w, n in counts])


def ways(rows, proxy, matched=False):
    def counts(pool):
        table = []
        for row in rows:
            m = int(row[pool + "_disagreements"])
            w = int(row[pool + "_wins"])
            n = min(m, 25)
            if matched:
                n = min(
                    n, int(row["source_disagreements"]), int(row["local_disagreements"])
                )
            table.append((m, w, n))
        return table

    a, b = counts("source"), counts("local")
    source = probs(a, "guarded")
    local = probs(b, "guarded")
    rate = local.mean()
    if not 0 < rate <= source.mean():
        raise ValueError("Unexpected switch frequency")
    empirical = probs(b, "empirical")
    if empirical.mean() < rate:
        raise ValueError("Cannot thin empirical rule")
    truth = np.array(
        [
            (2 * w - m) / int(row["source_cases"])
            for (m, w, n), row in zip(a, rows, strict=True)
        ]
    )
    return {
        "local": local,
        "source_original": source,
        "source_thinned": source * rate / source.mean(),
        "source_stricter": strongest(a, rate),
        "source_all": rank_switch(truth, rate),
        "non_safety_all": rank_switch(proxy, rate),
        "empirical_thinned": empirical * rate / empirical.mean(),
    }


def bands(matrix, groups, seed):
    keys, idx = np.unique(groups, return_inverse=True)
    k = len(keys)
    total = np.zeros((k, matrix.shape[1]))
    np.add.at(total, idx, matrix)
    count = np.bincount(idx)
    rng = np.random.default_rng(seed)
    draws = []
    for j in range(0, DRAWS, 100):
        sampled = rng.integers(k, size=(min(100, DRAWS - j), k))
        w = np.stack([np.bincount(ids, minlength=k) for ids in sampled])
        draws.append((w @ total) / (w @ count)[:, None])
    resamples = np.vstack(draws)
    return np.quantile(abs(resamples - matrix.mean(axis=0)).max(axis=1), 0.95)


def quality(g, p):
    earned = (p * g).mean()
    rate = p.mean()
    return {
        "switch_pct": 100 * rate,
        "gain_per_switch_pp": earned / rate,
        "increment_pp": earned,
        "loss_on_switch_pp": (p * np.maximum(-g, 0)).mean(),
        "foregone_benefit_pp": ((1 - p) * np.maximum(g, 0)).mean(),
        "loses_one_pct": 100 * (p * (g <= -1)).mean(),
        "loses_one_given_switch_pct": 100 * (p * (g <= -1)).mean() / rate,
    }


def compare(task, d):
    rows, bounds, splits = [], [], []
    g = d["gain"].mean(axis=0)
    for matched in (False, True):
        choices = ways(d["plan"], d["proxy"], matched)
        interventions = {}
        metrics = {k: quality(g, p) for k, p in choices.items()}
        loc = metrics["local"]
        ref = metrics["source_original"]
        for k, p in choices.items():
            if k != "source_original":
                agree(loc["switch_pct"], metrics[k]["switch_pct"])
                if k != "local":
                    interventions[k] = d["gain"] @ (choices["local"] - p) / len(g)
            rows.append({"matched_spend": int(matched), "policy": k, **metrics[k]})
        difference = loc["increment_pp"] - ref["increment_pp"]
        target = loc["increment_pp"] - metrics["source_thinned"]["increment_pp"]
        rate = metrics["source_thinned"]["increment_pp"] - ref["increment_pp"]
        agree(difference, target + rate)
        agree(
            100 * difference,
            (loc["gain_per_switch_pp"] - ref["gain_per_switch_pp"]) * loc["switch_pct"]
            + (loc["switch_pct"] - ref["switch_pct"]) * ref["gain_per_switch_pp"],
        )
        splits.append(
            {
                "matched_spend": int(matched),
                "quality_pp": target,
                "volume_pp": rate,
                "total_pp": difference,
            }
        )
        width = bands(
            np.column_stack(list(interventions.values())),
            [r["first_sha256"] for r in d["items"]],
            SEEDS[task],
        )
        for alt, vec in interventions.items():
            bounds.append(
                {
                    "matched_spend": int(matched),
                    "alternative": alt,
                    "local_minus_alt_pp": vec.mean(),
                    "lower": vec.mean() - width,
                    "upper": vec.mean() + width,
                    "seed": SEEDS[task],
                    "draws": DRAWS,
                }
            )
    return {"switch_quality": rows, "switch_bands": bounds, "decomposition": splits}


def replay(out):
    verify(DOC)
    results = {t: compare(t, data(t)) for t in SIZES}
    out.mkdir(parents=True)
    for key in next(iter(results.values())):
        write(
            out / f"{key}.csv",
            ({"task": t, **v} for t, tables in results.items() for v in tables[key]),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    replay(cli.parse_args().out)
