"""Exact model and peer averages plus passage-cluster uncertainty for binary panels."""

from dataclasses import dataclass

import numpy as np
from override_audit import OVERRIDE, audit, homogeneous_possible, witness

CONDITIONS = ("observed", "reassigned")
SEEDS = {"boolq": 95021, "imdb": 95022}
DRAWS = 4000


@dataclass(frozen=True)
class Panel:
    task: str
    models: tuple[str, ...]
    providers: tuple[str, ...]
    clusters: tuple[str, ...]
    votes: np.ndarray
    truth: np.ndarray

    def __post_init__(self):
        n, m = self.votes.shape
        if (
            self.task not in SEEDS
            or len(self.models) != m
            or len(set(self.models)) != m
            or len(self.providers) != m
            or len(self.clusters) != n
            or self.truth.shape != (n,)
            or set(np.unique(self.truth)) != {0, 1}
            or not np.isin(self.votes, (0, 1)).all()
            or m < 3
        ):
            raise ValueError("Inconsistent committee panel")

    def omit(self, provider):
        keep = np.array(self.providers) != provider
        return Panel(
            self.task,
            tuple(np.array(self.models)[keep]),
            tuple(np.array(self.providers)[keep]),
            self.clusters,
            self.votes[:, keep],
            self.truth,
        )


def peer_votes(panel, distinct_providers=False):
    """For each adviser return its weight and the peer pair's two unanimous events."""
    v = panel.votes.astype(float)
    nmodel = v.shape[1]
    if distinct_providers:
        tags, indices, counts = np.unique(
            panel.providers, return_inverse=True, return_counts=True
        )
        m = len(tags)
        if m < 3:
            raise ValueError("Three provider namespaces required")
        group = np.stack([v[:, indices == j].mean(axis=1) for j in range(m)], axis=1)
        weights = 1 / (m * counts[indices])
    else:
        m = nmodel
        group = v
        indices = np.arange(m)
        weights = np.full(m, 1 / m)

    def agree(frac):
        # Uniform ordered pair of distinct groups, excluding the adviser group.
        s = frac.sum(axis=1, keepdims=True) - frac
        squares = (frac**2).sum(axis=1, keepdims=True) - frac**2
        return ((s * s - squares) / ((m - 1) * (m - 2)))[:, indices]

    yes, no = agree(group), agree(1 - group)
    if min(yes.min(), no.min(), (1 - yes - no).min()) < -1e-10 or not np.isclose(
        weights.sum(), 1
    ):
        raise ValueError("Invalid peer probabilities")
    return weights, np.maximum(no, 0), np.maximum(yes, 0)


def masses(panel, no, yes, reassigned):
    """P(type,H) and P(type,H,H=Y), separately for each possible adviser."""
    h = panel.votes.astype(float)
    y = panel.truth[:, None]
    if reassigned:
        h = np.where(
            y == 1, h[panel.truth == 1].mean(axis=0), h[panel.truth == 0].mean(axis=0)
        )
    types = np.stack([no, np.maximum(0, 1 - yes - no), np.zeros_like(no), yes], axis=-1)
    total, good = [], []
    for advice, prob in enumerate((1 - h, h)):
        joint = types * prob[..., None]
        total.append(joint.mean(axis=0))
        good.append((joint * (y == advice)[..., None]).mean(axis=0))
    return np.stack(total, axis=-1), np.stack(good, axis=-1)


def metrics(p, x):
    q = x.sum()
    gain = witness(p, q, x, 1, False)
    wrong = ((p - x) * OVERRIDE).sum()
    harm = (x * OVERRIDE).sum()
    d = (p * OVERRIDE).sum()
    c = (p * OVERRIDE[:, ::-1]).sum()
    estimate, compatible, bias, sign, inside = "", "", "", "", ""
    if q > 0.5 + 1e-12:
        stats = audit(p, q)
        estimate = stats["estimate_pp"]
        compatible = int(homogeneous_possible(p, q, False))
        bias = estimate - gain
        inside = int(stats["lower_pp"] - 1e-8 <= estimate <= stats["upper_pp"] + 1e-8)
        sign = (
            "tie"
            if min(abs(estimate), abs(gain)) < 1e-8
            else "same"
            if gain * estimate > 0
            else "opposite"
        )
        if compatible and not inside:
            raise ValueError("Feasible estimate escaped sharp bounds")
    return {
        "adviser_pct": 100 * q,
        "majority_pct": 100 * q + gain,
        "corrected_pct": 100 * wrong,
        "lost_pct": 100 * harm,
        "override_pct": 100 * d,
        "opposite_override_pct": 100 * c,
        "gain_pp": gain,
        "estimate_pp": estimate,
        "bias_pp": bias,
        "compatible": compatible,
        "inside_marginal_bounds": inside,
        "sign": sign,
    }


def evaluate(panel, distinct=False, by_model=False):
    weights, no, yes = peer_votes(panel, distinct)
    allrows, models, observed = [], [], []
    for label in CONDITIONS:
        p, x = masses(panel, no, yes, label == "reassigned")
        pooled, truth = (np.einsum("i,ijk->jk", weights, z) for z in (p, x))
        allrows.append({"condition": label, **metrics(pooled, truth)})
        observed.append((pooled, truth))
        if by_model:
            for i, model in enumerate(panel.models):
                models.append(
                    {"adviser": model, "condition": label, **metrics(p[i], x[i])}
                )
    a, b = allrows
    if (
        abs(a["adviser_pct"] - b["adviser_pct"]) > 1e-8
        or abs(
            a["override_pct"]
            + a["opposite_override_pct"]
            - b["override_pct"]
            - b["opposite_override_pct"]
        )
        > 1e-8
    ):
        raise ValueError("Reassignment altered adviser quality or peer decisions")
    return allrows, models, observed


def resampling_inputs(panel):
    """Collapse observed moments once and recompute reassigned rates for each draw."""
    _, no, yes = peer_votes(panel)
    truth = panel.truth
    right = (panel.votes == truth[:, None]).astype(float)
    both_correct = np.where(truth[:, None] == 1, yes, no)
    both_wrong = np.where(truth[:, None] == 1, no, yes)
    observed = np.stack(
        [
            right,
            (1 - right) * both_correct,
            right * both_wrong,
            both_correct + both_wrong,
        ],
        axis=2,
    ).mean(axis=1)
    return truth, observed, np.hstack([right, both_correct, both_wrong])


def weighted(inputs, w):
    # w contains one nonnegative normalized set of question weights per row.
    truth, observed, cells = inputs
    q, rescues, losses, agreement = (w @ observed).T
    if np.any(q <= 0.5):
        raise ValueError("Inversion failed on at least one draw")
    corrected = np.zeros_like(q)
    broken = np.zeros_like(q)
    for cls in (0, 1):
        part = w[:, truth == cls]
        den = part.sum(axis=1, keepdims=True)
        if (den <= 0).any():
            raise ValueError("A resample lost a class")
        rate, win, lose = np.split(part @ cells[truth == cls], 3, axis=1)
        rate = rate / den
        corrected += ((1 - rate) * win).mean(axis=1)
        broken += (rate * lose).mean(axis=1)

    def rates(good, bad):
        g = good - bad
        est = (2 * q * (1 - q) * agreement - good - bad) / (2 * q - 1)
        return 100 * np.column_stack([g, est, est - g])

    a, b = rates(rescues, losses), rates(corrected, broken)
    return np.stack([a, b, a - b], axis=1)


def intervals(panel, reported, n=DRAWS):
    seed = SEEDS[panel.task]
    rng = np.random.default_rng(seed)
    labels, index = np.unique(panel.clusters, return_inverse=True)
    k = len(labels)
    inputs = resampling_inputs(panel)
    point = weighted(inputs, np.full((1, len(index)), 1 / len(index)))[0]
    fields = ("gain_pp", "estimate_pp", "bias_pp")
    anchor = [[r[f] for f in fields] for r in reported]
    if not np.allclose(point[:2], anchor, atol=1e-8, rtol=0):
        raise ValueError("Moment implementation differs from type counts")
    draws = []
    for start in range(0, n, 125):
        sample = rng.integers(k, size=(min(n - start, 125), k))
        weights = np.stack([np.bincount(r, minlength=k) for r in sample])[:, index]
        draws.append(weighted(inputs, weights / weights.sum(axis=1, keepdims=True)))
    lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    result = []
    for i, level in enumerate((*CONDITIONS, "observed_minus_reassigned")):
        for j, metric in enumerate(fields):
            result.append(
                {
                    "task": panel.task,
                    "condition": level,
                    "metric": metric,
                    "mean_pp": point[i, j],
                    "lower": lo[i, j],
                    "upper": hi[i, j],
                    "clusters": k,
                    "draws": n,
                    "seed": seed,
                }
            )
    return result
