"""Fit on explicitly sliced audit arrays. Scores are fractions, never percents."""

from dataclasses import dataclass

import numpy as np

RIDGES = ("ridge", "ridge_scaled")
RULES = ("equal", "empirical", "s", "v", "no_prior", *RIDGES)
TOL = 1e-12


@dataclass
class Fit:
    weights: dict[str, np.ndarray]
    mu: np.ndarray
    status: str
    no_prior_status: str


def choose(values, keys):
    """Stable final tie-break by index after the authors' random keys."""
    return int(np.lexsort((keys, -np.asarray(values)))[0])


def signed(votes):
    return np.where(votes < 0, 0.0, 2.0 * votes - 1)


def ridge(votes, y, penalty):
    x = signed(votes)
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * penalty, x.T @ (2.0 * y - 1))


def inputs(votes, y):
    valid = votes >= 0
    return np.where(valid, (votes == y[:, None]) - 0.5, 0.0), valid


def portfolio(x, valid, prior, nu, api):
    """Algorithm 1 with the authors' fallback flag preserved."""
    p = api.methods.posterior_mean(x, valid, prior, 2.0)
    base = api.methods.prior_covariance_matrix(prior)
    cov = api.methods.combined_covariance(x, valid, base, p["sd"], nu)
    w, status = api.portfolio.tangency_long_only(p["mu"], cov)
    return w, p["mu"], status


def fit(votes, y, keys, prior, nu, api):
    k, p = votes.shape
    x, m = inputs(votes, y)
    eq = np.ones(p) / p
    v, mu, status = portfolio(x, m, prior, nu, api)
    w = {"equal": eq, "s": np.eye(p)[choose(mu, keys)], "v": v}
    if k:
        cc = (votes == y[:, None]).sum(0)
        w["empirical"] = api.baselines.best_single_judge_weights(cc, m.sum(0), keys)
        mean = api.portfolio.masked_mean(x, m)[0]
        sigma = api.portfolio.lw_cov(x, m)[0]
        w["no_prior"], no_status = api.portfolio.tangency_long_only(mean, sigma)
        w["ridge"] = ridge(votes, y, 1.0)
        w["ridge_scaled"] = ridge(votes, y, k / 100.0)
    else:
        w["no_prior"], no_status = eq, "no_labels"
    for name, a in w.items():
        if not np.isfinite(a).all() or (
            name not in RIDGES and (a.min() < 0 or abs(a.sum() - 1) > TOL)
        ):
            raise ArithmeticError(f"Invalid weights for {name}")
    return Fit(w, mu, status, no_status)


def majority_credit(votes, y, w):
    """Two-label version of upstream weighted_majority_accuracy, item by item."""
    good = (votes == y[:, None]) @ w
    bad = (votes == 1 - y[:, None]) @ w
    return np.where(
        np.maximum(good, bad) == 0,
        0.0,
        np.where(abs(good - bad) <= TOL, 0.5, (good > bad).astype(float)),
    )


def linear_credit(votes, y, w):
    """Match the archive's unanimity and near-zero conventions with even panels."""
    x = signed(votes)
    margin = x @ w
    net = x.sum(1)
    n = np.count_nonzero(x, axis=1)
    prediction = np.where((np.abs(net) == n) | (np.abs(margin) <= 1e-8), net, margin)
    return np.where(n == 0, 0.0, (1 + np.sign(prediction) * (2 * y - 1)) / 2)


def credits(votes, y, weights):
    return {
        name: (linear_credit if name in RIDGES else majority_credit)(votes, y, w)
        for name, w in weights.items()
    }


def measure(scores, correct):
    individual = correct.mean(axis=0)
    result = {key: float(c.mean()) for key, c in scores.items()}
    result["h"] = float(individual.max())
    result.update(
        v_h=result["v"] - result["h"],
        h_s=result["h"] - result["s"],
        v_s=result["v"] - result["s"],
    )
    if result["h_s"] < -TOL or abs(result["v_h"] + result["h_s"] - result["v_s"]) > TOL:
        raise ArithmeticError("Single selection not nested in hindsight")
    return result


def diagnostics(votes, y, fit, correct, scores):
    """Complete cases, fair guesses on missing decisions and margins against a maximizer."""
    individual = correct.sum(axis=0)
    best = int(individual.argmax())
    diff = scores["v"] - correct[:, best]
    complete = (votes >= 0).all(1)
    selected = int(fit.weights["s"].argmax())
    observed = votes >= 0
    covered = observed @ fit.weights["v"] > 0
    fair_vote = scores["v"] + 0.5 * (~covered)
    fair_singles = correct + 0.5 * (~observed)
    row = {
        "h_id": best + 1,
        "h_ties": int((individual == individual.max()).sum()),
        "s_id": selected + 1,
        "v_rescue": np.maximum(diff, 0).mean(),
        "v_loss": np.maximum(-diff, 0).mean(),
        "n_complete": int(complete.sum()),
        "s_missing": int((~observed[:, selected]).sum()),
        "v_empty": int((~covered).sum()),
        "fair_v_h": fair_vote.mean() - fair_singles.mean(0).max(),
        "fair_v_s": fair_vote.mean() - fair_singles[:, selected].mean(),
    }
    if complete.any():
        d = measure({k: scores[k][complete] for k in ("v", "s")}, correct[complete])
        row.update(complete_v_h=d["v_h"], complete_v_s=d["v_s"])
    return row
