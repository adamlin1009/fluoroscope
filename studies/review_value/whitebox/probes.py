"""Fixed linear ridge and matched controls. Only training targets enter a fit."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata

from .worker import require

PENALTY = 8.0
SEED = 730109
CONTROLS = 256
REPS = 10_000
TASKS = ("tabfact", "boolq")
MODELS = ("text", "confidence", "final", "midpoint", "prompt", "geometry", "joint")
# Positive values mean lower Brier loss for the model named first.
CONTRASTS = (
    ("final", "confidence"),
    ("final", "midpoint"),
    ("final", "prompt"),
    ("confidence", "text"),
    ("geometry", "confidence"),
    ("joint", "confidence"),
    ("joint", "final"),
)


def centered(values, train, scalar=False):
    """No transductive standardization, clipping or length estimates."""
    require(values.ndim == 2 and len(values) == len(train) and train.any(), "Wrong block layout")
    x = values.astype(float, copy=True)
    x -= x[train].mean(axis=0)
    if scalar:
        scale = values[train].std(axis=0)
        good = (np.ptp(values[train], axis=0) > 0) & (scale > 0)
        x[:, ~good] = 0
        x[:, good] /= scale[good]
        np.clip(x, -5, 5, out=x)
        x -= x[train].mean(axis=0)
    return x


def design(values, train, scalar=False):
    x = centered(values, train, scalar)
    norm = np.sqrt(np.einsum("ij,ij->", x[train], x[train]) / train.sum())
    if norm <= 1e-12:
        return np.zeros_like(x)
    return x / norm


def gram(x, train):
    return x @ x[train].T


def solve(kernel, train, targets):
    """Unpenalized intercept and centered dual slope. Targets have training rows only."""
    require(
        targets.shape[0] == train.sum() and kernel.shape == (len(train), int(train.sum())),
        "Training-only targets or kernel missing",
    )
    a = kernel[train].copy()
    a.flat[:: a.shape[0] + 1] += PENALTY
    factor = cho_factor(a, lower=True, check_finite=False)
    intercept = targets.mean(axis=0)
    dual = cho_solve(factor, targets - intercept, check_finite=False)
    return intercept + kernel[~train] @ dual, factor, dual


def shuffled_targets(ytrain, corpus, n, rng):
    draws = np.tile(ytrain[:, None], (1, n + 1))
    for task in TASKS:
        idx = np.flatnonzero(corpus == task)
        for j in range(1, n + 1):
            draws[idx, j] = rng.permutation(ytrain[idx])
    return draws


def projections(raw, train, rng, n):
    """Each random direction is a separate scalar addition to the confidence model."""
    directions = rng.standard_normal((raw.shape[1], n))
    directions /= np.linalg.norm(directions, axis=0)
    z = centered(raw @ directions, train, scalar=True)
    scale = np.sqrt(np.mean(z[train] ** 2, axis=0))
    return np.divide(z, scale, out=np.zeros_like(z), where=scale > 0)


def rank_one(baseline, kernel, factor, dual, z, train):
    """Woodbury identity for many separate one-direction ridge controls."""
    z0 = z[train]
    partial = cho_solve(factor, z0, check_finite=False)
    residual = z[~train] - kernel[~train] @ partial
    beta = (dual @ z0) / (1 + (partial * z0).sum(axis=0))
    return baseline[:, None] + residual * beta


def fit(blocks, train, corpus, ytrain, n_controls=CONTROLS):
    require(train.dtype == np.bool_ and train.any() and (~train).any(), "Empty partition")
    require(set(corpus) <= set(TASKS), "Unplanned corpus")
    require(
        ytrain.shape == (int(train.sum()),) and np.isin(ytrain, [0, 1]).all(),
        "Expected training error indicators only",
    )
    rng = np.random.default_rng(SEED + 1)
    shuffled = shuffled_targets(ytrain, corpus[train], n_controls, rng)

    def kernel(name):
        return gram(
            design(blocks[name], train, name in {"scalar", "confidence", "geometry"}), train
        )

    text = kernel("scalar") + kernel("text")
    out = {"text": solve(text, train, ytrain)[0]}
    base = text + kernel("confidence")
    del text
    conf, factor, dual = solve(base, train, shuffled)
    out["confidence"] = conf[:, 0]
    z = projections(blocks["final"], train, rng, n_controls)
    random = rank_one(out["confidence"], base, factor, dual[:, 0], z, train)
    final = base + kernel("final")
    predicted = solve(final, train, shuffled)[0]
    out["final"] = predicted[:, 0]
    for key in ("midpoint", "prompt"):
        out[key] = solve(base + kernel(key), train, ytrain)[0]
    geometry = kernel("geometry")
    out["geometry"] = solve(base + geometry, train, ytrain)[0]
    out["joint"] = solve(final + geometry, train, ytrain)[0]
    scores = np.column_stack([out[name] for name in MODELS])
    require(np.isfinite(scores).all(), "Nonfinite prediction")
    return np.clip(scores, 0, 1), {
        "shuffled_labels": (np.clip(conf[:, 1:], 0, 1), np.clip(predicted[:, 1:], 0, 1)),
        "random_direction": (np.clip(conf[:, :1], 0, 1), np.clip(random, 0, 1)),
    }


def auc(y, score):
    n = int(y.sum())
    other = len(y) - n
    if not n or not other:
        return None
    rank = rankdata(score, method="average")
    return float((rank[y == 1].sum() - n * (n + 1) / 2) / (n * other))


def intervals(values):
    point = float(values[0]) if np.isfinite(values[0]) else None
    ok = np.isfinite(values[1:])
    lo, hi = (
        np.quantile(values[1:], [0.025, 0.975]).tolist() if ok.all() and ok.size else (None, None)
    )
    return dict(mean=point, low=lo, high=hi, defined=int(ok.sum()))


def task_bootstrap(loss, groups, strata, rng, reps):
    """Resample linked components once, then reuse the counts for all comparisons."""
    _, index = np.unique(groups, return_inverse=True)
    m = int(index.max()) + 1
    ncols = loss.shape[1] + 1
    stats = np.zeros((m, len(strata), ncols))
    for j, active in enumerate(strata.values()):
        np.add.at(
            stats[:, j], index[active], np.column_stack((np.ones(active.sum()), loss[active]))
        )
    flat = stats.reshape(m, -1)
    out = np.zeros((reps + 1, flat.shape[1]))
    out[0] = flat.sum(axis=0)
    for lower in range(1, reps + 1, 256):
        stop = min(reps + 1, lower + 256)
        weights = rng.multinomial(m, np.full(m, 1 / m), size=stop - lower)
        out[lower:stop] = weights @ flat
    out = out.reshape(reps + 1, len(strata), ncols)
    denominator = out[:, :, :1]
    return np.divide(
        out[:, :, 1:], denominator, out=np.full_like(out[:, :, 1:], np.nan), where=denominator > 0
    )


def comparisons(y, scores, groups, corpus, strata, reps=REPS):
    require(
        scores.shape == (len(y), len(MODELS)) and len(y) == len(corpus) == len(groups),
        "Held-out roster mismatch",
    )
    require(set(corpus) == set(TASKS), "Empty held-out task")
    require(
        len(set(zip(groups, corpus, strict=True))) == len(set(groups)),
        "Linked component split across corpora",
    )
    rng = np.random.default_rng(SEED)
    loss = (scores - y[:, None]) ** 2
    draws = {}
    for task in TASKS:
        mask = corpus == task
        draws[task] = task_bootstrap(
            loss[mask], groups[mask], {k: v[mask] for k, v in strata.items()}, rng, reps
        )
    draws["mean"] = (draws[TASKS[0]] + draws[TASKS[1]]) / 2
    rows = []
    for j, (stratum, valid) in enumerate(strata.items()):
        aucs = {}
        for task, b in draws.items():
            keep = valid if task == "mean" else valid & (corpus == task)
            row = dict(
                stratum=stratum,
                corpus=task,
                n=int(keep.sum()),
                components=len(set(groups[keep])),
                errors=int(y[keep].sum()),
                models={},
                gains={},
            )
            for k, key in enumerate(MODELS):
                if task == "mean":
                    a, both = [aucs[t, key] for t in TASKS]
                    value = (a + both) / 2 if a is not None and both is not None else None
                else:
                    value = auc(y[keep], scores[keep, k])
                    aucs[task, key] = value
                row["models"][key] = dict(brier=intervals(b[:, j, k]), auroc=value)
            for new, old in CONTRASTS:
                difference = b[:, j, MODELS.index(old)] - b[:, j, MODELS.index(new)]
                row["gains"][new + "_vs_" + old] = intervals(difference)
            rows.append(row)
    return rows


def placebo(y, corpus, unanimous, control, observed):
    """Diagnostics against real held-out targets. These are not permutation p-values."""
    result = {}
    for key, (base, augmented) in control.items():
        gain = (y[:, None] - base) ** 2 - (y[:, None] - augmented) ** 2
        masks = [unanimous & (corpus == task) for task in TASKS]
        if observed is None or any(not m.any() for m in masks):
            result[key] = None
            continue
        scores = np.mean([gain[m].mean(axis=0) for m in masks], axis=0)
        lo, mid, hi = np.quantile(scores, [0.025, 0.5, 0.975])
        result[key] = dict(
            n=len(scores),
            low=float(lo),
            median=float(mid),
            high=float(hi),
            mean=float(scores.mean()),
            at_least_observed=int((scores >= observed).sum()),
        )
    return result


def screen(rows, controls):
    def positive(x):
        return x is not None and x > 0

    gains = {(r["corpus"], r["stratum"]): r["gains"] for r in rows}
    primary = gains["mean", "unanimous"]
    observed = primary["final_vs_confidence"]["mean"]
    passed = {
        "positive_lower_vs_" + name: positive(primary["final_vs_" + name]["low"])
        for name in ("confidence", "midpoint", "prompt")
    }
    for task in TASKS:
        passed["positive_in_" + task] = positive(
            gains[task, "unanimous"]["final_vs_confidence"]["mean"]
        )
    for name in ("random_direction", "shuffled_labels"):
        control = controls[name]
        passed["above_" + name] = (
            control is not None and observed is not None and observed > control["high"]
        )
    passed["positive_varying_text"] = positive(
        gains["mean", "varying_text"]["final_vs_confidence"]["mean"]
    )
    return dict(conditions=passed, passed=all(passed.values()))


def evaluate(data, error, reps=REPS, n_controls=CONTROLS):
    train = data["train"]
    group = data["groups"]
    require(not set(group[train]) & set(group[~train]), "Training overlap")
    require(error.shape == train.shape and np.isin(error, [0, 1]).all(), "Missing outcome")
    scores, controls = fit(data["blocks"], train, data["corpus"], error[train], n_controls)
    masks = {k: v[~train] for k, v in data["strata"].items()}
    y = error[~train]
    corpus = data["corpus"][~train]
    rows = comparisons(y, scores, group[~train], corpus, masks, reps)
    primary = next(r for r in rows if r["stratum"] == "unanimous" and r["corpus"] == "mean")
    control = placebo(
        y, corpus, masks["unanimous"], controls, primary["gains"]["final_vs_confidence"]["mean"]
    )
    return dict(rows=rows, placebo=control, screen=screen(rows, control)), scores
