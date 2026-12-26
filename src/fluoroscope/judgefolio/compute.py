"""Collect split results without reading evaluation references during fitting."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .policies import RULES, choose, credits, diagnostics, fit, measure
from .settings import PRIMARY
from .study import BUDGETS, JUDGES, describe, splits, target


def arrays(f):
    return np.vstack([f.weights.get(k, np.full(JUDGES, np.nan)) for k in RULES])


def split_result(task, s, plan, api):
    """Fit every rule on copies restricted to the pilot. Then score on a common set."""
    point = {}
    for k in BUDGETS:
        ix = s.audit if k == -1 else s.audit[:k]
        if k > len(s.audit):
            continue
        point[k] = fit(task.V[ix], task.y[ix], s.keys[k], plan.prior, plan.nu, api)
    if PRIMARY not in point:
        raise ValueError(
            f"Cannot complete registered audit on {task.name} split {s.index}"
        )
    random = s.random[:PRIMARY]
    control = fit(
        task.V[random], task.y[random], s.keys[PRIMARY], plan.prior, plan.nu, api
    )
    # All-pilot comparator scores invalid votes as errors, unlike upstream empirical.
    full_winner = choose((task.V[s.audit] == task.y[s.audit, None]).sum(0), s.keys[-1])
    votes, y = task.V[s.ev], task.y[s.ev]
    correct = votes == y[:, None]
    random_metrics = measure(credits(votes, y, control.weights), correct)
    case_scores = []
    records = []
    for k, f in point.items():
        c = credits(votes, y, f.weights)
        metrics = measure(c, correct)
        extra = diagnostics(votes, y, f, correct, c)
        if abs(extra["v_rescue"] - extra["v_loss"] - metrics["v_h"]) > 1e-12:
            raise ArithmeticError("Incorrect net rescue")
        if k == PRIMARY:
            extra.update({f"random_{key}": val for key, val in random_metrics.items()})
        size = len(s.audit) if k == -1 else k
        row = dict(
            task=task.name,
            source=task.source_unit,
            split=s.index,
            budget=k,
            eval_n=len(y),
            pool=len(s.audit),
            labels=size,
            screen_calls=JUDGES * len(s.audit) if size else 0,
            audit_clusters=len(np.unique(task.cluster[s.audit[:size]])),
            eval_clusters=len(np.unique(task.cluster[s.ev])),
            status=f.status,
            no_prior_status=f.no_prior_status,
            v_effective=1 / (f.weights["v"] @ f.weights["v"]),
            v_positive=int((f.weights["v"] > 0).sum()),
            disjoint=correct[:, full_winner].mean(),
            **metrics,
            **extra,
        )
        w = np.array([f.weights[name] for name in c if not name.startswith("ridge")])
        direct = api.metrics.weighted_majority_accuracy(w, votes, y, 2)
        if not np.allclose(
            direct,
            [metrics[name] for name in c if not name.startswith("ridge")],
            atol=1e-12,
            rtol=0,
        ):
            raise ArithmeticError("Differences from upstream majority credit")
        records.append(row)
        case_scores.append(
            np.column_stack([c.get(name, np.full(len(y), np.nan)) for name in RULES])
        )
    return records, {
        "ev": s.ev,
        "audit": s.audit,
        "random": s.random,
        "correct": correct,
        "keys": np.array([s.keys[k] for k in BUDGETS]),
        "mu": np.array([f.mu for f in point.values()]),
        "weights": np.array([arrays(f) for f in point.values()]),
        "control": arrays(control),
        "individual": correct.mean(0),
        "credits": np.stack(case_scores, axis=1),
    }


def point(plan, root: Path, dest: Path, api):
    task = target(root, api, plan.row)
    path = dest / task.name
    path.mkdir(parents=True, exist_ok=True)
    parts = list(splits(task, plan, api))
    inventory = describe(plan, task, parts)
    records = []
    store = {"cluster": task.cluster}
    for s in parts:
        rows, d = split_result(task, s, plan, api)
        store.update({f"{key}_{s.index}": v for key, v in d.items()})
        records.extend(rows)
    if len(records) != len(BUDGETS) * len(parts):
        raise ValueError("Budget support changed")
    pd.DataFrame(records).to_csv(path / "point.csv", index=False)
    np.savez_compressed(path / "calculations.npz", **store)
    np.savez(path / "prior.npz", **plan.prior, nu=plan.nu)
    (path / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    return inventory["n"]
