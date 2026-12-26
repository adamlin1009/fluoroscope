"""Post-result question sensitivity for counts of harmed fixed advisers."""

from pathlib import Path

import numpy as np
from committee_math import DRAWS, SEEDS, peer_votes
from committee_source import DOC, TASKS, read, write
from replay_committee import VOTES, eligible, verify


def gains(panel, w):
    # A row is a set of question weights. Each column fixes one particular adviser.
    _, no, yes = peer_votes(panel)
    correct = (panel.votes == panel.truth[:, None]).astype(float)
    fixes = np.where(panel.truth[:, None], yes, no)
    losses = np.where(panel.truth[:, None], no, yes)
    observed = w @ (fixes * (1 - correct) - losses * correct)
    shuffled = np.zeros_like(observed)
    for cls in (0, 1):
        ids = panel.truth == cls
        weights = w[:, ids]
        rate = (weights @ correct[ids]) / weights.sum(axis=1, keepdims=True)
        shuffled += (weights @ fixes[ids]) * (1 - rate) - (weights @ losses[ids]) * rate
    return 100 * np.stack([observed, shuffled], axis=1)


def summarize(panel, reported, n=DRAWS):
    natural = np.full((1, len(panel.truth)), 1 / len(panel.truth))
    point = gains(panel, natural)[0]
    direct = np.array(
        [
            [
                float(r["gain_pp"])
                for r in reported
                if r["task"] == panel.task and r["condition"] == c
            ]
            for c in ("observed", "reassigned")
        ]
    )
    if not np.allclose(point, direct, rtol=0, atol=1e-8):
        raise ValueError("Fixed adviser gains disagree")
    seed = SEEDS[panel.task]
    rng = np.random.default_rng(seed)
    clusters, groups = np.unique(panel.clusters, return_inverse=True)
    k = len(clusters)
    samples = []
    for start in range(0, n, 125):
        ids = rng.integers(k, size=(min(n - start, 125), k))
        w = np.stack([np.bincount(r, minlength=k) for r in ids])[:, groups]
        samples.append(gains(panel, w / w.sum(axis=1, keepdims=True)))
    draws = np.concatenate(samples, axis=0)
    width = np.quantile(np.abs(draws - point).max(axis=(1, 2)), 0.95)
    for tag in ("harm", "control_benefit_to_harm"):

        def counts(a, radius, kind=tag):
            condition = a[..., 0, :] < -radius
            if kind == "control_benefit_to_harm":
                condition = condition & (a[..., 1, :] > radius)
            return condition.sum(axis=-1)

        dist = counts(draws, 1e-10)
        yield {
            "task": panel.task,
            "event": tag,
            "advisers": len(panel.models),
            "observed": counts(point, 1e-10),
            "half_width_pp": width,
            "minimum_count": counts(point, width),
            "maximum_count": counts(point, -width),
            "resampled_p025": np.quantile(dist, 0.025, method="inverted_cdf"),
            "resampled_median": np.quantile(dist, 0.5, method="inverted_cdf"),
            "resampled_p975": np.quantile(dist, 0.975, method="inverted_cdf"),
            "draws": n,
            "seed": seed,
        }


def report(out, root=VOTES):
    verify(root)
    reported = read(out / "advisers.csv")
    write(
        out / "count_sensitivity.csv",
        (row for t in TASKS for row in summarize(eligible(root, t, 1)[0], reported)),
    )


if __name__ == "__main__":
    import sys

    report(Path(sys.argv[1]) if len(sys.argv) > 1 else DOC / "results")
