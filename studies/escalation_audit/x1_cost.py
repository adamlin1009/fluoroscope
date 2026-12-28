"""Separate metering of the already scored X1 service traces. No pilot reads."""

from collections import defaultdict

import numpy as np

from .bank import archive
from .completion import logged
from .feedback import OLD

FIELDS = ("calls", "input", "output", "cached", "seconds", "usd")


def traces():
    from studies.draft_visibility.archive import BANK, checked, records
    from studies.review_or_resample.analysis import PUBLIC

    checked()
    costs = defaultdict(dict)
    for r in records(BANK / "joined/decisions.jsonl"):
        if r["corpus"] not in PUBLIC:
            continue
        t = costs[r["corpus"]]
        c = r["cost"]
        arr = np.array(
            [[j[f] for f in FIELDS] for j in [*c["blind"], c["solo"]]], float
        )
        if (
            arr.shape != (4, 6)
            or not np.isfinite(arr).all()
            or np.any(arr < 0)
            or np.min(arr[:, 0]) < 1
        ):
            raise ValueError("invalid archive meters")
        k = r["id"]
        if k in t and not np.array_equal(arr, t[k]):
            raise ValueError("inconsistent common role metering")
        t[k] = arr
    return {task: np.stack([d[i] for i in sorted(d)]) for task, d in costs.items()}


def account(bank, cost):
    """Expected totals over a fair coin choosing the live endpoint per group."""
    if cost.shape != (bank.n, 4, len(FIELDS)) or bank.shared_new != (0, 1, 3):
        raise ValueError("wrong archive")
    endpoints = (OLD, bank.shared_new)
    for name in ("old", "replacement", "common", "common_finish", "common_pair"):
        usage = np.zeros(cost.shape)
        latency = np.zeros(bank.n)
        extra = 0.0
        labels = 0.0
        for j, arm in enumerate(endpoints):
            prob = (
                float(j == 0)
                if name == "old"
                else float(j == 1)
                if name == "replacement"
                else 0.5
            )
            if not prob:
                continue
            simultaneous = (0, 1, 2, 3) if name == "common_pair" else arm
            usage[:, simultaneous] += prob * cost[:, simultaneous]
            latency += prob * cost[:, simultaneous, 4].max(axis=1)
            if name == "common_pair":
                labels += (
                    prob * (bank.actions(OLD) != bank.actions(bank.shared_new)).sum()
                )
            else:
                labels += prob * bank.emit(arm).handoff.sum()
            if name == "common_finish":
                _, c = logged(bank, arm, new=bank.shared_new)
                if c.max() > 1:
                    raise ValueError("one missing role at most")
                missing = 3 - j
                usage[:, missing] += prob * c[:, None] * cost[:, missing]
                latency += prob * c * cost[:, missing, 4]
                extra += prob * c.sum()
        nominal = (4 if name == "common_pair" else 3) * bank.n + extra
        totals = dict(zip(FIELDS, usage.sum(axis=(0, 1)), strict=True))
        yield {
            "task": bank.task,
            "roster": "archive",
            "policy": name,
            "inputs": bank.n,
            "groups": bank.g,
            "nominal": nominal,
            "deferred_calls": extra,
            "labels": labels,
            **totals,
            "retries": totals["calls"] - nominal,
            "latency_sum": latency.sum(),
            "mean_latency": latency.mean(),
            "tokens": totals["input"] + totals["output"],
        }


def meter():
    price = traces()
    for b in archive():
        yield from account(b, price[b.task])


if __name__ == "__main__":
    import argparse

    from .run import RESULTS, save, verify_aggregate

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aggregates", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.aggregates:
        verify_aggregate(RESULTS / "archive")
    else:
        save({"archive_usage": list(meter())}, RESULTS / "archive", args.check)
