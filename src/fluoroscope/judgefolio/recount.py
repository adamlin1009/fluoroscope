"""Second implementation from the release CSVs, with a different portfolio solver.

Only the file-validation code and paths are shared. This program never calls
the primary engine or upstream numerical functions. All probabilities use the
same assessment rows. Fail on any disagreement in the direct ballot recount.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

from .release import ROOT, prepare

B = 0.1661269062193232
KAPPA = 68.41322740707284
NU = 574.6822402566629
AUDITS = (0, 25, 50, 100, -1)
GRID = (*range(11), 15, 20, 25, 30, 50, 100, 200, -1)
NAMES = ("equal", "empirical", "s", "v", "no_prior", "ridge", "ridge_scaled")


def same(x, y, atol=1e-11):
    np.testing.assert_allclose(x, y, atol=atol, rtol=0, equal_nan=True)


def raw(root, r):
    csv = root / "data" / "votes" / r.split / f"{r.task}.csv"
    df = pd.read_csv(csv)
    gold = df.gold_majority.to_numpy()
    mask = gold >= 0
    v = df[[f"Judge{i:02d}" for i in range(1, 31)]].to_numpy()[mask]
    y = gold[mask, None]
    signed = np.select([v == -1, v == y], [0.0, 1.0], default=-1.0)
    return df.cluster.to_numpy()[mask], v, signed


def z(a):
    a = np.nan_to_num(a, nan=np.nanmean(a))
    return (a - a.mean()) / a.std() if a.std() > 1e-9 else np.zeros_like(a)


def mean(x):
    return 0.5 * x.sum(0) / np.maximum(np.count_nonzero(x, axis=0), 1)


def stats(x):
    # x contains correctness with sign. Flipping the orientation of an
    # entire row does not change agreement with its other 29 judges.
    rest = x.sum(1, keepdims=True) - x
    compare = (rest != 0) & (x != 0)
    agr = (rest * x > 0).sum(0) / np.where(compare.sum(0) > 0, compare.sum(0), np.nan)
    acc = (x > 0).sum(0) / np.where(
        (x != 0).any(0), np.count_nonzero(x, axis=0), np.nan
    )
    truth, other = z(acc), z(agr)
    residual = truth - other * (truth @ other) / max(other @ other, 1e-9)
    m = mean(x)
    a = np.where(x != 0, x * 0.5 - m, 0.0)
    a /= np.sqrt(np.maximum((a * a).sum(0), len(x) * 1e-12))
    corr = a.T @ a
    return residual, m.mean(), m.std(), corr[~np.eye(30, dtype=bool)].mean()


def history(inputs, family):
    """Independent family variance components and task-weighted direction."""
    fam = np.array([r[0] for r in inputs])
    resid = np.array([r[1] for r in inputs])
    names, idx, n = np.unique(fam, return_inverse=True, return_counts=True)
    center = np.array([resid[fam == name].mean(0) for name in names])
    within = ((resid - center[idx]) ** 2).mean() * len(fam) / (len(fam) - len(names))
    between = max(center.var(0, ddof=1).mean() - within * (1 / n).mean(), 1e-6)
    eta = np.clip(within / between, 0.01, 1000.0)
    match = fam == family
    direction = z(resid.mean(0))
    if match.any():
        direction = z(match.sum() * z(resid[match].mean(0)) + eta * direction)
    rows = np.array([r[2:] for r in inputs])
    sub = rows[match] if match.any() else rows
    return {
        "g": direction,
        "m0": np.median(sub[:, 0]),
        "sigma0": np.median(sub[:, 1]),
        "rho": sub[:, 2].mean(),
        "n_training_tasks": len(rows),
        "n_family": match.sum(),
        "eta": eta,
        "nu": NU,
        "kappa0": KAPPA,
        "b": B,
    }


def split_indices(cluster, votes, seeds):
    count = np.stack([(votes == label).sum(1) for label in (0, 1)], axis=1)
    q = count / np.maximum(count.sum(1, keepdims=True), 1)
    entropy = -(q * np.log2(np.where(q > 0, q, 1.0))).sum(1)
    shuffle = np.random.default_rng(seeds["split"])
    tie = np.random.default_rng(seeds["tie"])
    tags = np.unique(cluster)
    for index in range(20):
        which = shuffle.permutation(tags)[: len(tags) // 2]
        ev = np.isin(cluster, which)
        audit = np.flatnonzero(~ev)
        random = shuffle.permutation(audit)
        ordered = audit[np.lexsort((audit, -entropy[audit]))]
        keys = tie.random((len(GRID), 30))[[GRID.index(k) for k in AUDITS]]
        yield index, np.flatnonzero(ev), ordered, random, keys


def lw(x, m):
    """Use the fourth moment identity instead of an outer product per case."""
    n, p = x.shape
    if n < 2:
        return None
    a = np.where(x != 0, x * 0.5 - m, 0.0)
    c = a.T @ a / n
    if c.trace() <= 1e-12:
        return None
    target = c.trace() / p * np.eye(p)
    spread = np.square(c - target).sum()
    noise = (np.square(np.square(a).sum(1)).mean() - np.square(c).sum()) / n
    shrink = np.clip(noise / spread, 0.0, 1.0) if spread else 1.0
    return c + shrink * (target - c)


def posterior(x, h):
    """Posterior in shrinkage-factor form instead of precision form."""
    n = len(x)
    m = mean(x)
    t = n / (n + KAPPA / (1 - B * B))
    level = t * m.mean() + (1 - t) * h["m0"]
    a = np.clip(0.5 + level, 0.001, 0.999)
    count = np.count_nonzero(x, axis=0)
    noise = a * (1 - a) / np.maximum(count, 1)
    var = h["sigma0"] ** 2
    if n > 1:
        small = np.clip(m.var() - noise[count > 0].mean(), 0.0, var)
        var = (KAPPA * var + n * small) / (KAPPA + n)
    prior = level + B * np.sqrt(max(var, 1e-12)) * h["g"]
    shrink = np.where(
        count == 0, 0.0, 1.0 / (1 + noise / max(var * (1 - B * B), 1e-12))
    )
    mu = prior + (m - prior) * shrink
    sd = np.sqrt(0.25 - np.clip(mu, -0.499, 0.499) ** 2)
    c0 = np.outer(sd, sd) * h["rho"]
    np.fill_diagonal(c0, sd**2)
    c = lw(x, m)
    return mu, c0 if c is None else c0 + (c - c0) * (n / (NU + n)), c


def optimal(mean, cov):
    """A Cholesky factor turns the nonnegative quadratic into NNLS."""
    if mean.max() <= 0:
        return np.full(len(mean), 1 / len(mean))
    l = np.linalg.cholesky(cov)
    a = nnls(l.T, np.linalg.solve(l, mean), maxiter=1000)[0]
    return a / a.sum()


def tie_best(scores, keys):
    ids = np.flatnonzero(scores == scores.max())
    return ids[np.argmin(keys[ids])]


def tally(x, w):
    """Signed correct-minus-incorrect mass, by item and policy."""
    margin = x @ w.T
    covered = (x != 0).astype(float) @ (w > 0).T
    return np.where(
        covered == 0,
        0.0,
        np.where(abs(margin) <= 1e-12, 0.5, (margin > 0).astype(float)),
    )


def linear(x, w):
    d = x @ w
    pos = (x > 0).sum(1)
    neg = (x < 0).sum(1)
    t = np.where((np.abs(d) <= 1e-8) | (pos * neg == 0), pos - neg, d)
    return np.where(pos + neg == 0, 0.0, 0.5 + 0.5 * np.sign(t))


def all_scores(x, weights):
    scores = np.column_stack(
        [tally(x, weights[:5]), linear(x, weights[5]), linear(x, weights[6])]
    )
    scores[:, ~np.isfinite(weights).all(1)] = np.nan
    return scores


def verify_fit(x, prior, keys, w, status, no_status):
    """Refit the published and comparison estimators with independent arithmetic."""
    mu, cov, sample = posterior(x, prior)
    same(w[0], np.full(30, 1 / 30))
    i = int(w[2].argmax())
    same(w[2], np.eye(30)[i])
    same(mu[i], mu.max())
    if i != tie_best(mu, keys) and (mu.max() - mu < 1e-11).sum() < 2:
        raise ArithmeticError("Wrong posterior winner")
    alternate = optimal(mu, cov)
    if status == "fail":
        same(w[3], w[0])
    if len(x):
        n = np.count_nonzero(x, axis=0)
        acc = np.where(n > 0, (x > 0).sum(0) / np.maximum(n, 1), -np.inf)
        same(w[1], np.eye(30)[tie_best(acc, keys)])
        for idx, reg in [(5, 1.0), (6, len(x) / 100)]:
            design = np.vstack([x, np.sqrt(reg) * np.eye(30)])
            coef = np.linalg.lstsq(
                design, np.r_[np.ones(len(x)), np.zeros(30)], rcond=None
            )[0]
            same(w[idx], coef, atol=1e-8)
        zero = optimal(mean(x), np.eye(30) if sample is None else sample)
        if no_status == "fail":
            same(w[4], w[0])
    else:
        same(w[4], w[0])
        zero = w[0]
    return mu, alternate, zero


def draw_scores(x, weights, members):
    """Recompute credits direct from raw votes on all assessment draws."""
    agreement = weights @ (x > 0)
    high = agreement.max(1)
    old = agreement[:, (x > 0).sum(0).argmax()]
    v = tally(x, members).T
    return v, agreement, high, old


def joint_check(raw_x, train, ev, prior, keys, idx, tag, joint, stats):
    w = joint["weights"][:, idx]
    single = joint["selected"][:, idx]
    counts = joint["count"]
    fit = np.empty_like(w)
    for i, row in enumerate(counts):
        prefix = np.repeat(train, row[tag[train]])[:100]
        if len(prefix) != 100 or len(set(prefix)) != joint["unique"][i, idx]:
            raise ValueError("Incorrect joint prefix")
        mu, cov, _ = posterior(raw_x[prefix], prior)
        fit[i] = optimal(mu, cov)
        if single[i] != tie_best(mu, keys):
            same(mu[single[i]], mu.max())
            stats["near_tie"] += 1
    stats["refit_weight_max"] = max(stats["refit_weight_max"], abs(w - fit).max())
    for left in range(0, len(counts), 128):
        sl = slice(left, left + 128)
        f = counts[sl][:, tag[ev]].astype(float)
        f /= f.sum(1, keepdims=True)
        v, acc, high, old = draw_scores(raw_x[ev], f, w[sl])
        direct = np.stack(
            [(v * f).sum(1), acc[np.arange(len(f)), single[sl]], high, old], axis=1
        )
        expected = joint["score"][sl, idx]
        stats["max_joint_error"] = max(
            stats["max_joint_error"], abs(expected - direct).max()
        )
        same(direct, expected)
        other = tally(raw_x[ev], fit[sl]).T
        stats["joint_flips"] += int(np.count_nonzero((v != other) & (f > 0)))
        stats["joint_alternate_delta"] += ((other - v) * f).sum() / (len(counts) * 20)


def check_one(args):
    root, data, row, prior, seeds, history = args
    d = data / row.task
    meta = json.loads((d / "inventory.json").read_text())
    if meta["history"].split() != history:
        raise ValueError(f"Unexpected priors for {row.task}")
    with np.load(d / "prior.npz") as h:
        for k, val in prior.items():
            same(h[k], val)
    cluster, votes, x = raw(root, row)
    table = pd.read_csv(d / "point.csv").set_index(["split", "budget"])
    stats = {
        "task": row.task,
        "rows": len(x),
        "audits": 0,
        "weight_max": 0.0,
        "no_prior_weight_max": 0.0,
        "single_near_tie": 0,
        "point_flips": 0,
        "control_flips": 0,
        "primary_delta": 0.0,
        "point_error": 0.0,
        "refit_weight_max": 0.0,
        "max_joint_error": 0.0,
        "near_tie": 0,
        "joint_flips": 0,
        "joint_alternate_delta": 0.0,
    }
    with np.load(d / "refit.npz") as res:
        joint = dict(res)
    with np.load(d / "fixed.npz") as res:
        fixed = dict(res)
    stats["joint_fits"] = len(joint["count"]) * 20
    _, tag = np.unique(cluster, return_inverse=True)
    for r in (joint, fixed):
        same(r["count"].sum(1), tag.max() + 1)
    conditional = np.zeros_like(fixed["mean"])
    with np.load(d / "calculations.npz") as data:
        same(cluster, data["cluster"])
        for j, ev, tr, random, keys in split_indices(cluster, votes, seeds):
            for name, b in [
                ("ev", ev),
                ("audit", tr),
                ("random", random),
                ("keys", keys),
                ("correct", x[ev] > 0),
            ]:
                same(data[f"{name}_{j}"], b)
            weights = data[f"weights_{j}"]
            assessment = x[ev]
            records = []
            high = (assessment > 0).mean(0)
            leader = high.argmax()
            for k, budget in enumerate(AUDITS):
                r = table.loc[j, budget]
                prefix = tr[:budget] if budget > -1 else tr
                w = weights[k]
                mu, alt, zero = verify_fit(
                    x[prefix], prior, keys[k], w, r.status, r.no_prior_status
                )
                same(mu, data[f"mu_{j}"][k])
                if tie_best(mu, keys[k]) != w[2].argmax():
                    stats["single_near_tie"] += 1
                stats["weight_max"] = max(stats["weight_max"], abs(w[3] - alt).max())
                stats["no_prior_weight_max"] = max(
                    stats["no_prior_weight_max"], abs(w[4] - zero).max()
                )
                scores = all_scores(assessment, w)
                records.append(scores)
                direct = scores.mean(0)
                reported = np.array([r[key] for key in NAMES], float)
                stats["point_error"] = max(
                    stats["point_error"], np.nanmax(abs(direct - reported))
                )
                same(direct, reported)
                same(len(prefix), r.labels)
                same(r.s_id, w[2].argmax() + 1)
                same(r.h, high.max())
                same(r.h_id, leader + 1)
                same(r.h_ties, (high == high.max()).sum())
                same(r.v_h, direct[3] - high.max())
                same(r.h_s, high.max() - direct[2])
                same(r.v_s, direct[3] - direct[2])
                diff = scores[:, 3] - (assessment[:, leader] > 0)
                same(r.v_rescue, np.maximum(diff, 0).mean())
                same(r.v_loss, np.maximum(-diff, 0).mean())
                clean = (assessment != 0).all(1)
                if clean.any():
                    same(
                        r.complete_v_h,
                        diff[clean].mean()
                        + (assessment[clean, leader] > 0).mean()
                        - (assessment[clean] > 0).mean(0).max(),
                    )
                s_full = tie_best((x[tr] > 0).sum(0), keys[-1])
                same(r.disjoint, high[s_full])
                restored = tally(assessment, np.stack([alt, zero]))
                stats["point_flips"] += np.count_nonzero(restored[:, 0] != scores[:, 3])
                stats["control_flips"] += np.count_nonzero(
                    restored[:, 1] != scores[:, 4]
                )
                if budget == 100:
                    stats["primary_delta"] += (
                        restored[:, 0] - scores[:, 3]
                    ).mean() / 20
                    random_w = data[f"control_{j}"]
                    verify_fit(x[random[:100]], prior, keys[k], random_w, "", "")
                    same(
                        all_scores(assessment, random_w).mean(0),
                        np.array([r[f"random_{name}"] for name in NAMES]),
                    )
                stats["audits"] += 1
            full = np.stack(records, axis=1)
            same(full, data[f"credits_{j}"])
            for left in range(0, len(conditional), 256):
                sl = slice(left, left + 256)
                freq = fixed["count"][sl][:, tag[ev]].astype(float)
                denom = freq.sum(1)
                by_judge = freq @ (assessment > 0)
                by_rule = (freq @ full.reshape(len(ev), -1)).reshape(len(freq), 5, -1)
                conditional[sl, :, :7] += by_rule / denom[:, None, None] / 20
                conditional[sl, :, 7] += (by_judge.max(1) / denom)[:, None] / 20
                conditional[sl, :, 8] += (by_judge[:, leader] / denom)[:, None] / 20
            joint_check(x, tr, ev, prior, keys[3], j, tag, joint, stats)
    same(conditional, fixed["mean"])
    return stats


def run(part, data, out, root=ROOT, workers=4):
    prepare(part, root)
    tasks = pd.read_csv(root / "data/tasks.csv").query(
        "n_labels == 2 and gold_released == 1"
    )
    protocol = json.loads((root / "code/protocol.json").read_text())
    train = tasks[tasks.split == "train"]
    inputs = {r.task: (r.family, *stats(raw(root, r)[2])) for r in train.itertuples()}
    work = []
    for row in tasks[tasks.split == part].itertuples(index=False, name="Task"):
        excluded = protocol["excluded"].get(row.task, [])
        use = [
            r.task
            for r in train.itertuples()
            if r.source_unit != row.source_unit
            and r.task != row.task
            and r.task not in excluded
        ]
        prior = history([inputs[t] for t in use], row.family)
        work.append(
            (
                root,
                data,
                SimpleNamespace(**row._asdict()),
                prior,
                protocol["seeds"][row.task],
                use,
            )
        )
    results = []
    out.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=threadpool_limits, initargs=(1,)
    ) as pool:
        for r in pool.map(check_one, work):
            results.append(r)
            print(
                len(results),
                r["task"],
                "flips",
                r["point_flips"],
                r["joint_flips"],
                flush=True,
            )
    table = pd.DataFrame(results)
    table.to_csv(out, index=False)
    print(table.drop(columns=["task"]).max().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("train", "test"))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
