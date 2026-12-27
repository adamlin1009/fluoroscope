"""Supplementary choice-of-action check. No generation, fit, or pre-release path."""

import itertools
import json
import lzma
from pathlib import Path
import sys

import numpy as np

from studies.review_value.evaluation.ranking import source_draws
from studies.review_value.evaluation.schema import NEW, SEED, validate

X = Path(__file__).resolve().parents[1]
V = X.parent / "review_value"


def tally(votes, y):
    if None in votes:
        return 0.0
    twice = 2 * votes.count(y)
    return 0.5 if twice == len(votes) else float(twice > len(votes))


def effects(row):
    y = row["label"]
    votes = row["drafts"]
    if None in votes[:3]:
        return [0.0] * 3
    r = (
        sum(
            tally([row["reads"][j][i] for j, i in enumerate(order)], y)
            for order in itertools.permutations(range(3))
        )
        / 6
    )
    baseline = tally(votes[:3], y)
    return [x - baseline for x in (r, tally(votes, y), tally(row["blind"], y))]


def top_tenth(score, valid, freq, actions):
    """Accumulate desired 10ths inside score levels. No arbitrary tie-breaking."""
    unique, inv = np.unique(score[valid], return_inverse=True)
    support = {"eligible": int(valid.sum()), "distinct": len(unique)}
    if not len(unique):
        return np.zeros((len(freq), 3)), support
    order = np.argsort(-inv, kind="stable")
    edges = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
    eligible = np.flatnonzero(valid)[order]
    gain = actions[eligible]
    out = np.empty((len(freq), 3))
    for j in range(0, len(freq), 128):
        block = freq[j : j + 128]
        rep = block[:, eligible].astype(np.int64)
        mass = np.add.reduceat(rep, edges, axis=1)
        slots = rep.sum(axis=1, keepdims=True)
        left = np.cumsum(mass, axis=1) - mass
        picked = np.clip(slots - 10 * left, 0, 10 * mass)
        if not np.array_equal(picked.sum(axis=1), slots.ravel()):
            raise ArithmeticError("Invalid quota")
        prob = picked / np.maximum(1, 10 * mass)
        weights = rep * np.repeat(prob, np.diff(np.r_[edges, len(order)]), axis=1)
        out[j : j + len(rep)] = (weights @ gain) / block.sum(axis=1, keepdims=True)
        if j == 0:
            i = np.flatnonzero(picked[0])[-1]
            support.update(
                above=int(left[0, i]),
                at=int(mass[0, i]),
                fraction=float(prob[0, i]),
                exact_edge=bool(picked[0, i] == 10 * mass[0, i]),
            )
    return out, support


def summary(g, expected):
    def ci(x):
        return (100 * np.r_[x[0], np.quantile(x[1:], [0.025, 0.975])]).tolist()

    results = {key: ci(d) for key, d in zip(("review", "sample6", "blind"), g.T, strict=True)}
    results["review_minus_sample6"] = ci(g[:, 0] - g[:, 1])
    results["review_minus_blind"] = ci(g[:, 0] - g[:, 2])
    ref = expected["actions_10_pp"]
    for tag in ("review", "sample6", "blind"):
        target = (
            expected["contrasts_pp"]["10"]["value_minus_risk"]
            if tag == "review"
            else ref[tag + "_value_minus_risk"]
        )
        np.testing.assert_allclose(results[tag], target, rtol=0, atol=1e-9)
    return results


def extra(rows, routing):
    tasks, _ = validate(rows)
    rng = np.random.default_rng(SEED)
    reps = routing["reps"]
    result = {"seed": SEED, "draws": reps, "by_task": {}, "boundary": {}}
    parts = []
    for task, pairs in tasks.items():
        freq, _ = source_draws(pairs, rng, reps)
        if task not in NEW:
            continue
        records = [p["olmo"] for p in pairs]
        matrix = np.array([effects(r) for r in records])
        valid = np.array([None not in r["drafts"][:3] for r in records])
        delta = np.zeros((len(freq), 3))
        result["boundary"][task] = {}
        for name, sign in (("risk", -1), ("value", 1)):
            score = np.array([(r["pred"] or {}).get(name, 0.0) for r in records])
            g, check = top_tenth(score, valid, freq, matrix)
            result["boundary"][task][name] = check
            delta += sign * g
        result["by_task"][task] = summary(delta, routing["by_task"][task]["olmo"])
        parts.append(delta)
    if len(parts) != len(NEW):
        raise ValueError("Missing transfer task")
    result["equal_task_pp"] = summary(np.mean(parts, axis=0), routing["macro"]["new"]["olmo"])
    return result


def main():
    sys.path.insert(0, str(X / "engine"))
    import release
    from common import digest, put

    receipt = json.loads((X / "results/manifest.json").read_text())
    source = V / "results/routing.json.xz"
    if receipt["reports"]["routing"] != digest(source) or receipt["join"] != release.verify():
        raise ValueError("Expected original scored release first")
    outputs = extra(release.analysis_inputs()[0], json.loads(lzma.decompress(source.read_bytes())))
    put(X / "results/diagnostics.json", outputs)
    print(outputs["equal_task_pp"])


if __name__ == "__main__":
    main()
