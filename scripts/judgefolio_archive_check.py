"""Independent signed-ballot recount of the two exploratory five-member archives.

No evaluator or fitting functions from the original experiment are imported.
Use only the tracked observation packets. Read the old results for assertions.
"""

import argparse
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.stats import binom

BASE = Path("docs/research")
OLD = BASE / "judge-ties"
# A positive signed vote agrees with the preferred answer. Reorienting both
# predictors and response by the reference preserves the ordinary ridge loss.
ALL = np.array(list(product((-1, 1), repeat=5)), float)
BITS = 2 ** np.arange(4, -1, -1)
OUTER = (ALL[:, :, None] * ALL[:, None, :]).reshape(32, 25)
MAJ = ALL.sum(1) > 0
BUDGETS = (25, 50, 100, "all")
REPS = 500


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def ballots(source, phase):
    root = BASE / ("monotone" if source == "rb2" else "local-information")
    idx, lab, votes = [
        read(root / "votes" / f"{phase}_{s}.csv") for s in ("index", "labels", "votes")
    ]
    assert [v["id"] for v in idx] == [v["id"] for v in lab]
    y = np.array([int(r["reference"]) for r in lab])
    names = [v["model"] for v in votes]
    panels = list(combinations(range(len(names)), 5))
    if source == "rb2":
        w = 2 if phase == "pilot" else 4
        ranks = (
            np.array([list(map(int, v["ordering"])) for v in votes])
            .reshape(len(names), -1, w)
            .transpose(1, 2, 0)
        )
        target = ranks[np.arange(len(y)), y]
        rivals = ranks[np.arange(w) != y[:, None]].reshape(len(y), w - 1, -1)
        signed = np.sign(target[:, None] - rivals)
        assert np.all(signed != 0)
        groups = [r["group"] for r in idx]
    else:
        priority = [r["model"] for r in read(root / "prior/order.csv")]
        panels = [
            sorted(t, key=lambda i: priority.index(names[i]))
            for t in panels
            if len({names[i].split("/")[0] for i in t}) == 5
        ]
        x = np.array(
            [[{"T": 0, "1": 1, "0": -1}[c] for c in v["votes"]] for v in votes]
        ).T
        signed = (x * (2 * y[:, None] - 1))[:, None, :]
        groups = [r["first_sha256"] for r in idx]
    return signed, groups, np.array(panels), names


def observations(source):
    p, pg, panels, names = ballots(source, "pilot")
    e, groups, roster, judges = ballots(source, "evaluation")
    assert names == judges and np.array_equal(roster, panels)
    assert len(set(pg)) == len(pg) and set(pg).isdisjoint(groups) and np.all(p)
    pilot = ((p[:, 0, panels] > 0) @ BITS).T
    # A tied member tosses a fair, independent coin, integrated exactly.
    ternary = np.array(list(product((-1, 0, 1), repeat=5)))
    law = np.prod((1 + ternary[:, None] * ALL) / 2, axis=2)
    ids = (1 + e[:, :, panels]) @ (3 ** np.arange(4, -1, -1))
    return pilot, groups, ids, law, panels, (1 + e.mean(axis=1)) * 50


def histogram(indices):
    n = indices.shape[-1]
    sub = indices.reshape(-1, n)
    codes = sub + np.arange(len(sub))[:, None] * 32
    return np.bincount(codes.ravel(), minlength=32 * len(sub)).reshape(-1, 32)


def fitted_score(freq, outcomes):
    """Fit with unit penalty, then decide each of the 32 answer profiles."""
    freq = freq.copy()
    freq[:, [0, 31]] = 0
    gram = (freq @ OUTER).reshape(-1, 5, 5) + np.eye(5)
    coef = np.linalg.solve(gram, (freq @ ALL)[:, :, None])[:, :, 0]
    margin = coef @ ALL.T
    correct = np.where(np.abs(margin) <= 1e-8, MAJ, margin > 0)
    correct[:, 0] = False
    correct[:, -1] = True
    return (correct.reshape(len(outcomes), -1, 32).mean(axis=1) * outcomes).sum(1)


def points(src, pilot, outcomes, h):
    ref = {
        (int(r["team"]), r["budget"]): float(r["ridge"])
        for r in read(OLD / "results/team_sums.csv")
        if r["source"] == src and r["group"] == "all"
    }
    seed, draws = (96101, 4096) if src == "rb2" else (97101, 16384)
    values = []
    for i, row in enumerate(pilot):
        d = row[(row != 0) & (row != 31)]
        rng = np.random.default_rng([seed, i])
        ix = rng.permuted(
            np.broadcast_to(np.arange(len(d), dtype=np.int32), (draws, len(d))), axis=1
        )[:, :100]
        for k in BUDGETS:
            freq = histogram(d[None] if k == "all" else d[ix[:, :k]])
            v = fitted_score(freq, outcomes[i : i + 1])[0]
            values.append(
                {
                    "source": src,
                    "team": i,
                    "budget": k,
                    "ridge": v,
                    "h": h[i],
                    "gap": v - h[i],
                    "error": v - ref[i, str(k)],
                }
            )
    err = max(abs(r["error"]) for r in values)
    if err > 1e-8:
        raise ValueError((src, "saved team score", err))
    print(src, "teams", len(pilot), "max error", err, flush=True)
    return values


def subsets(sizes, rng, reps, k=100):
    """Floyd samples. Keep a Boolean membership map per team and draw."""
    if min(sizes) < k:
        raise ValueError("Short disagreement pool")
    start = sizes[:, None] - k
    used = np.zeros((len(sizes) * reps, sizes.max()), bool)
    offsets = np.arange(len(used)).reshape(-1, reps)
    positions = np.empty((*offsets.shape, k), np.int32)
    for j in range(k):
        u = rng.integers(start + j + 1, size=offsets.shape, dtype=np.int32)
        collision = used[offsets, u]
        used[offsets, u] = True
        used[offsets[collision], (start[:, 0] + j)[np.nonzero(collision)[0]]] = True
        positions[:, :, j] = np.where(collision, start + j, u)
    return positions


def joint(src, pilot, groups, ids, law, teams, individual):
    seed, draws = (97801, 32) if src == "rb2" else (97802, 128)
    rng = np.random.default_rng(seed)
    uniq, tag = np.unique(groups, return_inverse=True)
    ev = rng.integers(len(uniq), size=(REPS, len(uniq)))
    counts = np.stack([np.bincount(row, minlength=len(uniq)) for row in ev])[:, tag]
    weights = counts / counts.sum(1, keepdims=True)
    pilots = rng.integers(pilot.shape[1], size=(REPS, pilot.shape[1]))
    # Average within prompts, then resample whole prompt clusters. Avoid
    # keeping a huge item by team by configuration array in memory.
    means = np.empty((REPS, len(teams), 32))
    for left in range(0, len(teams), 32):
        sub = law[ids[:, :, left : left + 32]].mean(1)
        means[:, left : left + 32] = 100 * (
            weights @ sub.reshape(len(groups), -1)
        ).reshape(REPS, -1, 32)
    hi = (weights @ individual)[:, teams].max(2).mean(1)
    ref = [
        r
        for r in read(OLD / "sensitivity" / src / "draws.csv")
        if r["budget"] == r["group"] == "all"
    ]
    result = []
    for r, slots in enumerate(pilots):
        pool = pilot[:, slots]
        disagree = (pool != 0) & (pool != 31)
        sizes = disagree.sum(1)
        indices = subsets(sizes, rng, draws) + (sizes.cumsum() - sizes)[:, None, None]
        v = fitted_score(histogram(pool[disagree][indices]), means[r]).mean()
        full = fitted_score(histogram(pool), means[r]).mean()
        assert int(ref[r]["min_eligible"]) == min(sizes) and int(ref[r]["rep"]) == r
        error = full - float(ref[r]["ridge"])
        if abs(error) > 1e-8:
            raise ValueError((r, src, error))
        result.append(
            {
                "source": src,
                "rep": r,
                "h": hi[r],
                "v100": v,
                "v_all": full,
                "gap100": v - hi[r],
                "gap_all": full - hi[r],
                "full_error": error,
                "min_eligible": min(sizes),
            }
        )
        if (r + 1) % 100 == 0:
            print(src, r + 1, flush=True)
    return result


def order_limits(values, p):
    """Rank limits for simulation noise in a quantile, conditional on the archive."""
    left, right = np.asarray(binom.interval(0.95, len(values), p), int)
    if not (0 < left <= right < len(values)):
        raise ValueError("More draws needed for this quantile")
    return np.sort(values)[[left - 1, right]]


def summarize(source, values, resamples):
    x = np.array([r["gap100"] for r in resamples])
    rows = []
    for k in BUDGETS:
        g = [r for r in values if r["budget"] == k]
        row = {
            "source": source,
            "budget": k,
            "teams": len(g),
            "ridge": np.mean([r["ridge"] for r in g]),
            "h": np.mean([r["h"] for r in g]),
            "gap": np.mean([r["gap"] for r in g]),
            "max_point_error": max(abs(r["error"]) for r in g),
        }
        if k == 100:
            row["max_full_refit_error"] = max(abs(r["full_error"]) for r in resamples)
            row["min_eligible"] = min(r["min_eligible"] for r in resamples)
            for p, label in ((0.025, "lower"), (0.975, "upper")):
                row[label] = np.quantile(x, p)
                row[label + "_mc_low"], row[label + "_mc_high"] = order_limits(x, p)
        rows.append(row)
    return [{key: row.get(key, "") for key in rows[2]} for row in rows]


def run(source, out):
    pilot, groups, ids, law, teams, individual = observations(source)
    out.mkdir(parents=True, exist_ok=True)
    score = np.stack(
        [law[ids[:, :, i]].mean(axis=(0, 1)) * 100 for i in range(len(pilot))]
    )
    h = individual.mean(0)[teams].max(1)
    values = points(source, pilot, score, h)
    write(out / f"{source}-teams.csv", values)
    for k in BUDGETS:
        print(
            source,
            k,
            np.mean([r["gap"] for r in values if r["budget"] == k]),
            flush=True,
        )
    resamples = joint(source, pilot, groups, ids, law, teams, individual)
    write(out / f"{source}-draws.csv", resamples)
    write(out / f"{source}-summary.csv", summarize(source, values, resamples))
    print(
        source,
        "100 pp",
        np.percentile([r["gap100"] for r in resamples], [2.5, 50, 97.5]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=("rb2", "shp"))
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
