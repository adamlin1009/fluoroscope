"""DV1c. Coupled changes to exactly one assigned natural draft on a closed archive."""

import argparse
import csv
from itertools import permutations
from pathlib import Path

import numpy as np

from studies.review_or_resample.analysis import PUBLIC, READERS, WRITERS

from .archive import NAMES, check, coded, load
from .retrospective import averages, ratio, summary
from .transitions import endpoints

SEED = 731207
K, L = np.array(list(permutations(range(6), 2))).T
REST = np.array([[z for z in range(6) if z not in (k, ell)] for k, ell in zip(K, L, strict=True)])


def focal(w, r, j):
    """An opposite pair is fixed at the OTHER two readers, in both possible orders."""
    left, right = [i for i in range(3) if i != j]
    ok = (w[:, K] < 2) & (w[:, L] < 2) & (w[:, K] != w[:, L])
    a, b = r[:, left, K], r[:, right, L]
    pivotal = (a < 2) & (b < 2) & (a != b)
    weight = ok / ok.sum(1)[:, None]
    x = r[:, j, REST]
    y = np.where(
        (a == 2)[:, :, None] | (b == 2)[:, :, None] | (x == 2),
        2,
        ((a + b)[:, :, None] + x >= 2).astype(int),
    )

    def probabilities(v):
        def given(s):
            keep = w[:, REST] == s
            den = keep.sum(2)
            check((den[ok] > 0).all(), "Missing alternative focal draft")
            return np.stack([((v == h) & keep).sum(2) / np.maximum(1, den) for h in range(3)])

        return given(0), given(1)

    def avg(z):
        return (z * weight).sum(1)

    lo, hi = probabilities(y)
    before, after = probabilities(x)
    same_issued = sum(2 * p[0] * p[1] for p in (lo, hi))
    same_category = sum(1 - (p * p).sum(0) for p in (lo, hi))
    cross_issued = lo[0] * hi[1] + lo[1] * hi[0]
    cross_category = 1 - (lo * hi).sum(0)
    old = before[0] * after[1] - before[1] * after[0]
    signed = lo[0] * hi[1] - lo[1] * hi[0]
    check(np.allclose((signed - old * pivotal)[ok], 0), "Pivotal identity failed")
    z = dict(
        toward=avg(lo[0] * hi[1]),
        against=avg(lo[1] * hi[0]),
        signed=avg(signed),
        reader_signed=avg(old),
        pivotal=avg(pivotal),
        reverse=avg(cross_issued),
        different=avg(cross_category),
        one_sided=avg(cross_category - cross_issued),
        issuance_to_correct=avg(lo[2] * hi[1]),
        correct_to_defer=avg(lo[1] * hi[2]),
        issuance_to_wrong=avg(lo[2] * hi[0]),
        wrong_to_defer=avg(lo[0] * hi[2]),
        # These two without-replacement rates are used ONLY for a 3-3 bank.
        same_reverse=avg(same_issued),
        same_different=avg(same_category),
    )
    for k, name in enumerate(NAMES):
        z["D_minus_" + name] = avg(lo[k])
        z["D_plus_" + name] = avg(hi[k])
    return z


def collapse(bank, recovery=False):
    w, r, b = coded(bank, recovery)
    masks, base, votes = endpoints(bank, recovery)
    mass = masks["split"].mean(1)
    both = ((w == 1).sum(1) >= 2) & ((w == 0).sum(1) >= 2)
    balanced = ((w == 1).sum(1) == 3) & ((w == 0).sum(1) == 3)
    check(
        np.array_equal(both, masks["majority_correct"].any(1) & masks["majority_wrong"].any(1)),
        "Support mismatch",
    )
    rows = [focal(w[both], r[both], j) for j in range(3)]
    f = {k: np.mean([x[k] for x in rows], axis=0) for k in rows[0]}
    for name, vals in zip(READERS, rows, strict=True):
        for k in ("signed", "reader_signed", "pivotal"):
            f[f"{name}_{k}"] = vals[k]
    # An ordered 2-1 triple has two interchangeable majority slots. Each becomes
    # the focal reader equally often, so the conditional marginals must agree.
    for h, name in enumerate(NAMES):
        f["C_" + name] = (base[both] == h).astype(float)
        for tag, s in (("minus", "wrong"), ("plus", "correct")):
            use = masks["majority_" + s][both]
            value = ((votes[both] == h).mean(2) * use).sum(1) / use.sum(1)
            check(np.allclose(f["D_" + tag + "_" + name], value), "Unpaired marginal mismatch")
    f["right_change"] = f["D_plus_correct"] - f["C_correct"]
    f["wrong_change"] = f["D_minus_correct"] - f["C_correct"]
    f["separation"] = f["right_change"] - f["wrong_change"]
    f["balanced_change"] = 0.5 * (f["right_change"] + f["wrong_change"])
    check(
        np.allclose(
            f["separation"], f["signed"] + f["issuance_to_correct"] - f["correct_to_defer"]
        ),
        "Missingness decomposition failed",
    )
    f["excess_reverse"] = f["reverse"] - f["same_reverse"]
    f["excess_different"] = f["different"] - f["same_different"]
    result = {
        ("base", "split"): mass,
        ("base", "eligible"): both.astype(float),
        ("base", "three_each"): balanced.astype(float),
    }
    for method, weight in (("split", mass * both), ("uniform", both), ("three_each", balanced)):
        result[method, "weight"] = weight.astype(float)
        for k, v in f.items():
            if k.startswith(("excess_", "same_")) and method != "three_each":
                continue
            a = np.zeros(len(w))
            a[both] = v
            result[method, k] = a * weight
    return result


def report(values, keys, task, writer, recovery):
    data = dict(zip(keys, values.T, strict=True))

    def emit(method, key, a):
        return [task, writer, "recovered" if recovery else "original", method, key, *summary(a)]

    for (method, k), v in data.items():
        if method == "base":
            yield emit(method, k, v)
        elif k == "weight":
            yield emit(method, "screened_mass", v)
            if method == "split":
                yield emit(method, "split_fraction", ratio(v, data["base", "split"]))
        else:
            yield emit(method, k, ratio(v, data[method, "weight"]))


def run(archive, draws=10_000):
    seen = set()
    for recovery in (False, True):
        rng = np.random.default_rng(SEED)
        pooled = []
        for task in PUBLIC:
            table = archive.tables[task]
            links = [archive.clusters[k] for k in table.groups[table.group_index]]
            check(
                links == [archive.clusters[archive.roster[i]["group"]] for i in archive.ids[task]],
                "Input/group order changed",
            )
            if not recovery:
                check(not seen.intersection(links), "Task link")
                seen.update(links)
            rows = [collapse(table.writers[k], recovery) for k in WRITERS]
            keys = list(rows[0])
            mat = np.column_stack([mapping[k] for mapping in rows for k in keys])
            values = averages(mat, links, rng, draws).reshape(draws + 1, len(rows), len(keys))
            pooled.append(values)
            # Release task and writer marginals separately. Tiny crossed cells stay private.
            yield from report(values.mean(1), keys, task, "equal", recovery)
        vals = np.mean(pooled, 0)
        for j, key in enumerate(WRITERS):
            yield from report(vals[:, j], keys, "equal", key, recovery)
        yield from report(vals.mean(1), keys, "equal", "equal", recovery)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = list(run(load()))
    with args.output.open("x", newline="") as out:
        csv.writer(out, lineterminator="\n").writerows(
            [
                [
                    "task",
                    "writer",
                    "channel",
                    "weight",
                    "measure",
                    "point",
                    "lower",
                    "upper",
                    "undefined",
                ],
                *result,
            ]
        )
