"""Attribute alternate-solver differences flagged by the frozen numerical recount.

This supplementary audit uses the saved votes, histories, membership, counts
and portfolio weights. It never runs the original optimizer or changes a fit.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fluoroscope.judgefolio.recount import optimal, posterior, raw, tally
from fluoroscope.judgefolio.release import ROOT, STUDY, prepare


def inspect_task(item):
    folder, task, flips, mean_delta = item
    p = folder / task
    clusters, _, x = raw(ROOT, SimpleNamespace(task=task, split="test"))
    ids = np.unique(clusters, return_inverse=True)[1]
    with np.load(p / "prior.npz") as data:
        prior = dict(data)
    with np.load(p / "refit.npz") as data:
        counts = data["count"]
        flags = data["flags"]
        weights = data["weights"]
    changes = []
    with np.load(p / "calculations.npz") as store:
        for j in range(20):
            tr = store[f"audit_{j}"]
            ev = store[f"ev_{j}"]
            trials = ids[ev]
            order = ids[tr]
            alt = np.empty_like(weights[:, j])
            for i, count in enumerate(counts):
                ix = np.repeat(tr, count[order])[:100]
                mu, cov, _ = posterior(x[ix], prior)
                alt[i] = optimal(mu, cov)
            original = weights[:, j]
            diff = tally(x[ev], alt).T - tally(x[ev], original).T
            freq = counts[:, trials]
            changed = (diff != 0) & (freq > 0)
            for i in np.flatnonzero(changed.any(1) | (flags[:, j] != "ok")):
                mask = changed[i]
                observed = (x[ev[mask]] != 0).astype(float)
                support = observed @ original[i]
                other = observed @ alt[i]
                margin = abs(x[ev[mask]] @ original[i])
                delta = diff[i] @ freq[i] / freq[i].sum()
                changes.append(
                    {
                        "task": task,
                        "split": j,
                        "rep": i,
                        "upstream_status": flags[i, j],
                        "changed": int(mask.sum()),
                        "max_margin": float(margin.max(initial=0)),
                        "max_valid_mass": float(support.max(initial=0)),
                        "tiny_to_empty": int(
                            ((support > 0) & (support < 1e-12) & (other == 0)).sum()
                        ),
                        "max_weight_change": abs(original[i] - alt[i]).max(),
                        "split_delta": delta,
                        "macro_draw_delta": delta / (20 * 12),
                    }
                )
    assert sum(v["changed"] for v in changes) == flips
    np.testing.assert_allclose(
        sum(v["split_delta"] for v in changes) / (20 * len(counts)),
        mean_delta,
        rtol=0,
        atol=1e-12,
    )
    return changes


def verify(folder, dest):
    prepare("test")
    results = STUDY / "results"
    summary = pd.read_csv(results / "recount.csv")
    inputs = [
        (folder, r.task, r.joint_flips, r.joint_alternate_delta)
        for r in summary.itertuples()
        if r.joint_flips
    ]
    with ProcessPoolExecutor(3, initializer=threadpool_limits, initargs=(1,)) as pool:
        changes = pd.DataFrame(
            [r for group in pool.map(inspect_task, inputs) for r in group]
        )
    changes.to_csv(dest, index=False)
    delta = changes.groupby("rep").macro_draw_delta.sum()
    v = pd.read_csv(results / "refit_draws.csv.gz").set_index("rep").v_h
    alt = v.add(delta, fill_value=0)
    print(
        changes.groupby("upstream_status").agg(
            {
                "rep": "count",
                "changed": "sum",
                "tiny_to_empty": "sum",
                "max_margin": "max",
                "max_weight_change": "max",
            }
        )
    )
    print("Max change across macro draws (pp)", 100 * (alt - v).abs().max())
    print("Mean shift (pp)", 100 * (alt - v).mean())
    print(
        "Primary sensitivity endpoints (pp)",
        100 * v.quantile([0.025, 0.975]).to_numpy(),
    )
    print(
        "Alternate numerical endpoints (pp)",
        100 * alt.quantile([0.025, 0.975]).to_numpy(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    verify(**vars(args))
