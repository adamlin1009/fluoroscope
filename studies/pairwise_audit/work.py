"""No model calls. Incremental split work and complete service cost from X1 traces."""

import json
import lzma
from itertools import combinations, product

import numpy as np

from studies.draft_visibility.archive import BANK, OLD, records
from studies.review_or_resample.policy_cost import WORK, LATENCY, _bank, _wave
from studies.review_or_resample.analysis import PUBLIC, WRITERS
from .design import STARTS, SLOTS, WEIGHTS, TOTAL, NAMES, require
from .replay import BLIND
from .estimates import SUITES, WRITER_SETS


def work(cube, unaided):
    """One row per split. Sum costs except latency (parallel stage maximum)."""
    add = cube.sum(axis=1).mean(axis=1)
    peaks = cube[:, np.arange(3), SLOTS, LATENCY].max(2)
    latency = peaks @ WEIGHTS.T / TOTAL
    result = {}
    for k, nm in enumerate(NAMES):
        v = add.copy()
        v[:, LATENCY] = latency[:, k]
        result[nm] = v
    for r, nm in enumerate(BLIND):
        # The two remaining slots are independent under both A and B.
        x = cube.copy()
        x[:, r] = unaided[:, r, None, :]
        v = x.sum(axis=1).mean(axis=1)
        duration = x[:, np.arange(3), SLOTS, LATENCY].max(2)
        v[:, LATENCY] = duration.mean(1)
        require(
            np.allclose(duration @ WEIGHTS[:2].T / TOTAL, v[:, [LATENCY]], atol=1e-12),
            "Fixed reader latency depends on lottery",
        )
        result[nm] = v
    result["blind_random"] = sum(result[nm] for nm in BLIND) / 3
    result["gemma"] = unaided[:, 1]
    result["unaided"] = _wave(unaided)
    result["writer"] = np.zeros_like(add)
    two = add * (2 / 3)
    two[:, LATENCY] = (
        sum(
            np.maximum(cube[:, i, :, None, LATENCY], cube[:, j, None, :, LATENCY]).mean(axis=(1, 2))
            for i, j in combinations(range(3), 2)
        )
        / 3
    )
    result["pair"] = two
    return result


def fields(x):
    d = dict(zip(WORK, x, strict=True))
    return dict(
        **d,
        tokens=d["input"] + d["output"],
        retries=d["calls"] - d["requests"],
        uncached_input=d["input"] - d["cached"],
    )


def ledger(rows, b, mode):
    costs = _bank(rows)
    require(np.array_equal(costs.votes < 0, b.drafts == 2), "Writer cost alignment")
    require(np.array_equal(costs.read_ok[mode, :, :3], b.reads != 2), "Reader cost alignment")
    require(np.array_equal(costs.blind_ok[mode, :, :3], b.blind != 2), "Blind cost alignment")
    first = _wave(costs.drafts[:, STARTS]).mean((0, 1))
    cube = np.stack([costs.reads[mode, b.source[:, None], r, b.slots] for r in range(3)], axis=1)
    unaided = costs.blind[mode, b.source, :3]
    totals = work(cube, unaided)
    return (first, b.trigger.mean(), {k: v.sum(0) / b.trigger.size for k, v in totals.items()})


def ledgers(archive, banks):
    # Read only previously scored chains. Restrict cache to the cost scorer's fields.
    selected = {}
    for row in records(BANK / "joined/decisions.jsonl"):
        if row["corpus"] in PUBLIC:
            key = row["id"], row["writer"]
            require(key not in selected, "Duplicate cost row")
            selected[key] = row
    published = json.loads(lzma.decompress((OLD / "results/cost.json.xz").read_bytes()))
    totals = {}
    verified = 0
    for t, w in product(PUBLIC, WRITERS):
        rows = [selected.pop((uid, w)) for uid in archive.ids[t]]
        for mode in (False, True):
            first, rate, sums = ledger(rows, banks[t, w, mode], int(mode))
            totals[t, w, mode] = (first, rate, sums)
            original = published["by_task"][t]["writers"][w]["recovered" if mode else "all20"]
            for name, old in (
                ("distributed", "review"),
                ("gemma", "fresh_gemma"),
                ("unaided", "fresh_panel"),
                ("writer", "writer3"),
            ):
                expected = original["policies"][old]
                for metric, x in fields(first + sums[name]).items():
                    require(
                        np.isclose(x, expected[metric], atol=1e-11, rtol=1e-10),
                        f"X1 cost mismatch {t} {w} {name} {metric}",
                    )
                    verified += 1
    require(not selected, "Extra cost records")
    rows = []
    for (scope, tasks), (tag, writers), mode in product(
        SUITES.items(), WRITER_SETS.items(), (False, True)
    ):
        if scope.startswith("without_") or (mode and scope != "all"):
            continue
        group = [totals[t, w, mode] for t, w in product(tasks, writers)]
        initial = np.mean([z[0] for z in group], axis=0)
        p = np.mean([z[1] for z in group])
        for action in group[0][2]:
            leg = np.mean([z[2][action] for z in group], axis=0)
            for unit, x in (("split_extra", leg / p), ("service", initial + leg)):
                rows.append(
                    dict(
                        scope=scope,
                        writer=tag,
                        format="recovered" if mode else "natural",
                        stage=unit,
                        arm=action,
                        **fields(x),
                    )
                )
    return rows, verified
