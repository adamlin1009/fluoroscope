"""Training routines. All indices refer to whole cases, never to assignments."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax
from sklearn.ensemble import GradientBoostingRegressor

from .features import SEED, columns, learn, matrix
from .runtime import ABLATIONS, DIRECT, head, linear, score, standardize, trees

PENALTIES = (30, 3, 0.3, 0.03, 0.003)
LOG_PENALTIES = PENALTIES[1:]
DEPTH = (1, 2)


def folds(rows, selected, n, tag):
    """Balance by corpus, preserving whole linked clusters without stratifying on outcomes."""
    batches = defaultdict(list)
    for i in selected:
        batches[rows[i]["component"]].append(int(i))
    if len(batches) < n:
        raise ValueError("Too few components")

    def lottery(key):
        return sha256(f"{SEED}:{tag}:{key}".encode()).hexdigest()

    load = [Counter() for _ in range(n)]
    chunks = [[] for _ in range(n)]
    for group in sorted(batches, key=lambda g: (-len(batches[g]), lottery(g))):
        indices = batches[group]
        counts = Counter(rows[i]["corpus"] for i in indices)

        def priority(j, counts=counts, group=group):
            balance = sum(load[j][k] * freq for k, freq in counts.items())
            return balance, len(chunks[j]), lottery(f"{group}:{j}")

        j = min(range(n), key=priority)
        chunks[j].extend(indices)
        load[j].update(counts)
    result = [np.array(sorted(a), dtype=int) for a in chunks]
    if any(len(a) == 0 for a in result):
        raise ValueError("Empty fold")
    return result


def design(x):
    return np.column_stack([np.ones(len(x)), x])


def ridge(x, y, penalty):
    """Columns of y are separate fits with the same design and regularization."""
    a = design(x)
    gram = a.T @ a
    gram[1:, 1:] += (len(x) * penalty) * np.eye(x.shape[1])
    return np.linalg.solve(gram, a.T @ y)


def fit_joint(x, y, penalty):
    """A single six-cell model trained against fractional transition frequencies."""
    a = design(x)
    shape = (a.shape[1], y.shape[1])
    start = np.zeros(shape)
    start[0] = np.log(np.maximum(y.mean(axis=0), 1e-8))
    start[0] -= start[0].mean()

    def objective(flat):
        b = flat.reshape(shape)
        logp = log_softmax(a @ b, axis=1)
        loss = -(y * logp).sum() / len(y) + penalty * (b[1:] ** 2).sum() / 2
        grad = a.T @ (np.exp(logp) - y) / len(y)
        grad[1:] += penalty * b[1:]
        return loss, grad.ravel()

    return optimize(objective, start.ravel()).reshape(shape).tolist()


def optimize(objective, start):
    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 600, "maxls": 50},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ArithmeticError(f"Model failed to converge: {result.message}")
    return result.x


def fit_head(x, y, penalty):
    """Fractional event labels. Positive and negative mass get equal training weight."""
    rate = float(y.mean())
    if not 0 < rate < 1:
        return dict(constant=rate)
    weight = (1 - rate) / rate
    positive, negative = weight * y, 1 - y
    denom = (positive + negative).sum()
    a = design(x)

    def objective(b):
        logits = a @ b
        terms = positive * np.logaddexp(0, -logits) + negative * np.logaddexp(0, logits)
        loss = terms.sum() / denom + penalty * (b[1:] ** 2).sum() / 2
        residual = (positive + negative) * expit(logits) - positive
        grad = a.T @ residual / denom
        grad[1:] += penalty * b[1:]
        return loss, grad

    b = optimize(objective, np.zeros(a.shape[1]))
    return dict(coefficients=b.tolist(), weight=weight)


def fit_boost(x, y, depth, verify):
    """Export only numerical splits and leaf values, never a Python pickle."""
    model = GradientBoostingRegressor(
        n_estimators=48,
        max_depth=depth,
        learning_rate=0.06,
        min_samples_leaf=60,
        random_state=SEED,
        loss="squared_error",
    ).fit(x, y)

    def flatten(tree, node):
        if tree.children_left[node] == -1:
            return float(tree.value[node, 0, 0]) * model.learning_rate
        return [
            int(tree.feature[node]),
            float(tree.threshold[node]),
            flatten(tree, tree.children_left[node]),
            flatten(tree, tree.children_right[node]),
        ]

    params = dict(
        initial=float(model.init_.constant_.item()),
        trees=[flatten(estimator[0].tree_, 0) for estimator in model.estimators_],
    )
    np.testing.assert_allclose(trees(verify, params), model.predict(verify), rtol=0, atol=1e-12)
    return params


@dataclass
class Partition:
    x: np.ndarray
    train: np.ndarray
    test: np.ndarray
    y: np.ndarray
    params: dict
    basis: object

    @property
    def names(self):
        return self.params["features"]

    @property
    def direct(self):
        _, harm, lost, correction, wrong, deferred = self.y.T
        return np.column_stack([correction + wrong + deferred, correction - harm - lost])

    @property
    def heads(self):
        return {"rescue": self.y[:, 3], "loss": self.y[:, 1:3].sum(axis=1)}


def partition(features, y, train, test):
    if len(np.intersect1d(train, test)):
        raise ValueError("Overlap in fit and validation cases")
    basis = learn(features.documents, train)
    x, names = matrix(features, basis)
    reference = x[train]
    center, sd = reference.mean(axis=0), reference.std(axis=0)
    inverse = np.divide(1, sd, out=np.zeros_like(sd), where=sd > 1e-12)
    params = dict(features=list(names), center=center.tolist(), inverse=inverse.tolist())
    return Partition(x, train, test, y, params, basis)


def axis(key, view):
    return key if view == "full" else f"{key}_{view}"


def squared_error(y, guess, lower):
    return np.sum((y - guess.clip(lower, 1)) ** 2), len(y)


def losses(p):
    """Yield validation loss numerators and denominators. No decision-gain tuning."""
    z = standardize(p.x, p.params)
    train, test = p.train, p.test
    y = p.direct
    for view in ABLATIONS:
        x = z[:, columns(p.names, view)]
        for penalty in PENALTIES:
            beta = ridge(x[train], y[train], penalty)
            guesses = linear(x[test], beta)
            for j, key in enumerate(DIRECT):
                yield axis(key, view), penalty, squared_error(y[test, j], guesses[:, j], -j)
    for penalty in LOG_PENALTIES:
        params = fit_joint(z[train], p.y[train], penalty)
        logp = log_softmax(linear(z[test], params), axis=1)
        yield "joint", penalty, (-(p.y[test] * logp).sum(), len(test))
        for name, outcome in p.heads.items():
            params = fit_head(z[train], outcome[train], penalty)
            pred, _ = head(z[test], params)
            pos = outcome[test] * params.get("weight", 1)
            neg = 1 - outcome[test]
            pred = pred.clip(1e-15, 1 - 1e-15)
            loss = -(pos * np.log(pred) + neg * np.log1p(-pred)).sum()
            yield name, penalty, (loss, (pos + neg).sum())
    for j, key in enumerate(DIRECT):
        for depth in DEPTH:
            params = fit_boost(z[train], y[train, j], depth, z[test])
            yield axis(key, "boost"), depth, squared_error(y[test, j], trees(z[test], params), -j)


def tune(rows, feature_set, y, train, n, tag):
    totals = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
    ledger = []
    for holdout in folds(rows, train, n, tag):
        keep = np.setdiff1d(train, holdout)
        p = partition(feature_set, y, keep, holdout)
        ledger.append(holdout.tolist())
        for key, value, (num, den) in losses(p):
            totals[key][value] += [num, den]
    mean = {
        key: {v: float(num / den) for v, (num, den) in grid.items()} for key, grid in totals.items()
    }
    # Insertion order is strongest first, or shallowest tree first.
    choices = {key: min(grid, key=grid.get) for key, grid in mean.items()}
    return choices, mean, ledger


def final_models(p, choices):
    """Fit the selected settings on exactly this partition's training set."""
    z = standardize(p.x, p.params)
    train, test = p.train, p.test
    y = p.direct
    slopes, boost = {}, {}
    for view in ABLATIONS:
        subset = columns(p.names, view)
        for j, key in enumerate(DIRECT):
            name = axis(key, view)
            beta = ridge(z[train][:, subset], y[train, j], choices[name])
            full = np.zeros(z.shape[1] + 1)
            full[0] = beta[0]
            full[np.asarray(subset) + 1] = beta[1:]
            slopes[name] = full.tolist()
    for j, key in enumerate(DIRECT):
        name = axis(key, "boost")
        boost[name] = fit_boost(z[train], y[train, j], choices[name], z)
    panel_failure = p.y[:, [1, 2, 4, 5]].sum(axis=1)
    match = ridge(z[train], np.column_stack([y[:, 0], panel_failure])[train], choices["value"])
    slopes.update(
        risk_same_penalty=match[:, 0].tolist(),
        panel_failure_raw=match[:, 1].tolist(),
        value_raw=slopes["value"],
    )
    params = dict(
        **p.params,
        selected=choices,
        ridge=slopes,
        boost=boost,
        joint=fit_joint(z[train], p.y[train], choices["joint"]),
    )
    for name, event in p.heads.items():
        params[name] = fit_head(z[train], event[train], choices[name])
    check = score(p.x, p.names, params)
    return params, {k: a[test] for k, a in check.items()}
