"""DV1. A source is resampled once for all its outcomes. Public output is aggregate only."""

import argparse
from copy import deepcopy
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from studies.review_or_resample.analysis import PUBLIC, READERS, WRITERS
from .archive import NAMES, SEED, PRIVATE, check, load
from .transitions import features, independent_counts, STRATA

B = 10_000


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 1e-12)


def summary(series):
    scaled = np.array(series, dtype=float) * 100
    bad = int((~np.isfinite(scaled[1:])).sum())
    if not np.isfinite(scaled[0]):
        return [None, None, None, bad]
    low, high = [None, None] if bad else np.quantile(scaled[1:], [0.025, 0.975])
    return [round(float(v), 8) if v is not None else None for v in (scaled[0], low, high)] + [bad]


def averages(a, clusters, rng, reps):
    """Normalize by the number of represented inputs, including repeated clusters."""
    names, ix, ns = np.unique(clusters, return_inverse=True, return_counts=True)
    totals = np.zeros((len(names), a.shape[1]))
    np.add.at(totals, ix.reshape(-1), a)
    out = np.empty((reps + 1, a.shape[1]))
    out[0] = a.mean(0)
    for i in range(0, reps, 256):
        n = min(256, reps - i)
        g = len(names)
        samples = rng.integers(g, size=(n, g))
        counts = (
            np.bincount((np.arange(n)[:, None] * g + samples).ravel(), minlength=n * g)
            .reshape(n, g)
            .astype(float)
        )
        out[i + 1 : i + 1 + n] = (counts @ totals) / (counts @ ns)[:, None]
    return out


def report_task(task, w, all_metrics, records):
    def put(kind, tag, metric, values):
        records.append([task, w, kind, tag, metric, *summary(values)])

    for tag in STRATA:
        f = {k: val for (s, r, k), val in all_metrics.items() if r == "panel" and s == tag}
        mass = f["mass"]
        for k, v in f.items():
            put("panel_input", tag, k, v)
            if k != "mass":
                put("panel_conditional", tag, k, ratio(v, mass))
        if tag in ("unanimous", "first"):
            continue
        readers = [
            {k: v for (s, name, k), v in all_metrics.items() if s == tag and name == r}
            for r in READERS
        ]
        pool = {k: np.mean([f[k] for f in readers], axis=0) for k in readers[0]}
        for r, f in zip((*READERS, "pooled"), [*readers, pool], strict=True):
            if task != "equal" and (tag != "split" or (w != "equal" and r != "pooled")):
                continue
            denominator = {
                "rescue_if_right_advice": "old_wrong",
                "wrong_start_gap": "old_wrong",
                "wrong_to_good_while_bad": "old_wrong",
                "spoil_if_wrong_advice": "old_correct",
                "lost_if_wrong_advice": "old_correct",
                "defer_if_wrong_advice": "old_correct",
                "correct_start_gap": "old_correct",
                "correct_to_bad_while_good": "old_correct",
            }
            for name in ("right", "wrong"):
                f[name + "_shift"] = f[name + "_repeat_D"] - f[name + "_repeat_C"]
                for k in ("repeat_D", "repeat_C", "shift"):
                    denominator[name + "_" + k] = name + "_both"
            for k in ("mass", "overall_competence"):
                put(r, tag, k, f[k])
            v = {
                k: ratio(z, f[denominator.get(k, "mass")])
                for k, z in f.items()
                if k not in ("mass", "overall_competence")
            }
            v["spoil_minus_rescue"] = v["spoil_if_wrong_advice"] - v["rescue_if_right_advice"]
            v["excess_wrong_shift"] = v["wrong_shift"] - v["right_shift"]
            v["asymmetry_of_gaps"] = v["correct_start_gap"] - v["wrong_start_gap"]
            for k, z in v.items():
                put(r, tag, k, z)


def assign_fold(g):
    return hashlib.sha256((str(SEED) + "/" + g).encode()).digest()[0] % 2


def skill(a, clusters, rng, reps, channel):
    """Use separated source folds. A tie predicts no ordering."""
    x = np.stack(
        [
            np.stack(
                [
                    a[channel, r, k]
                    for k in (
                        "overall_competence",
                        "old_correct",
                        "spoil_if_wrong_advice",
                        "mass",
                        "yield_gap",
                    )
                ],
                1,
            )
            for r in READERS
        ],
        1,
    )
    stats = []
    fold = np.array(list(map(assign_fold, clusters)))
    for half in [0, 1]:
        data = x[fold == half]
        draws = averages(
            data.reshape(len(data), -1), np.array(clusters)[fold == half], rng, reps
        ).reshape(reps + 1, 3, -1)
        stats.append(
            (
                draws[:, :, 0],
                ratio(draws[:, :, 2], draws[:, :, 1]),
                ratio(draws[:, :, 4], draws[:, :, 3]),
            )
        )

    def ranked(m):
        diffs = []
        for half in [0, 1]:
            train = stats[half][0]
            test = stats[1 - half][m]
            for i, j in combinations(range(3), 2):
                diffs.append(np.sign(train[:, i] - train[:, j]) * (test[:, i] - test[:, j]))
        return np.mean(diffs, axis=0)

    return np.stack([ranked(1), ranked(2)], 1)


def label_stress(correct, wrong):
    """Contributions have population weights already. A reference reversal exchanges C and W."""
    delta = np.sort(wrong - correct)
    base = float(correct.sum())
    minv = base + np.r_[0, delta.cumsum()]
    maxv = base + np.r_[0, delta[::-1].cumsum()]
    crossed = np.flatnonzero((minv <= 1e-13) if base > 0 else (maxv >= -1e-13))
    reversed_sign = np.flatnonzero((minv < -1e-13) if base > 0 else (maxv > 1e-13))
    return dict(
        minimum_strict_reversal=int(reversed_sign[0])
        if abs(base) > 1e-13 and len(reversed_sign)
        else None,
        original_pp=base * 100,
        minimum_to_zero_or_across=int(crossed[0]) if len(crossed) else None,
        fixed_k_pp={
            str(n): [minv[n] * 100, maxv[n] * 100]
            for n in (1, 5, 10, 25, 50, 100, 250, 500)
            if n <= len(delta)
        },
        symmetric_flip_expected_pp={
            str(p): 100 * (base + p * delta.sum()) for p in (0.01, 0.05, 0.1)
        },
    )


def run(archive, reps):
    rng, other, cross = np.random.SeedSequence(SEED).spawn(3)
    rng, other, cross = map(np.random.default_rng, (rng, other, cross))
    pooled = None
    table = []
    sensitivity = []
    skill_draws = []
    weighted = []
    common = []
    seen = set()
    naive = []
    for task in PUBLIC:
        t = archive.tables[task]
        row_groups = t.groups[t.group_index]
        check(
            list(row_groups) == [archive.roster[i]["group"] for i in archive.ids[task]],
            "Source order changed",
        )
        clusters = [archive.clusters[g] for g in row_groups]
        check(not seen.intersection(clusters), "Cross-task link")
        seen.update(clusters)
        data = [features(t.writers[m]) for m in WRITERS]
        keys = list(data[0])
        matrix = np.stack([np.column_stack([d[k] for k in keys]) for d in data], axis=1)
        split_masses = matrix[:, :, keys.index(("split", "panel", "mass"))]
        delta = matrix[:, :, keys.index(("split", "panel", "change_correct"))]
        co = np.column_stack([split_masses.prod(1), delta * split_masses[:, ::-1]])
        common.append(averages(co, row_groups, deepcopy(rng), reps))
        draws = averages(matrix.reshape(len(matrix), -1), row_groups, rng, reps).reshape(
            reps + 1, 2, len(keys)
        )
        avg = {k: matrix[:, :, j].mean(1) for j, k in enumerate(keys)}
        ref = np.column_stack(
            [avg["split", "panel", "change_" + k] for k in ("correct", "wrong", "defer")]
        )
        sensitivity.append(averages(ref, clusters, other, reps))
        weighted.append(ref / (len(matrix) * len(PUBLIC)))
        skill_draws.append(
            np.stack(
                [
                    skill(avg, clusters, deepcopy(cross) if ch == "split" else cross, reps, ch)
                    for ch in ("split", "recovered")
                ],
                1,
            )
        )
        # q is the probability that correct-issued status differs on a random assigned split.
        naive.append(dict(task=task, n=len(matrix), groups=len(set(clusters))))
        for writer, series in zip(
            (*WRITERS, "equal"), [draws[:, 0], draws[:, 1], draws.mean(1)], strict=True
        ):
            report_task(task, writer, dict(zip(keys, series.T, strict=True)), table)
        if pooled is None:
            pooled = draws.copy()
        else:
            pooled += draws
    pooled /= len(PUBLIC)
    for writer, series in zip(
        (*WRITERS, "equal"), [pooled[:, 0], pooled[:, 1], pooled.mean(1)], strict=True
    ):
        report_task("equal", writer, dict(zip(keys, series.T, strict=True)), table)
    joint = pooled.mean(1)
    scalar = independent_counts(archive)
    original = np.array(
        [[joint[0, keys.index(("split", "panel", f"{a}_to_{b}"))] for b in NAMES] for a in NAMES]
    )
    check(np.allclose(scalar, original, atol=1e-12, rtol=0), "Scalar recount disagrees")
    allsource = np.vstack(weighted)
    link = np.mean(sensitivity, axis=0)
    check(
        abs(100 * link[0, 0] + 0.046) < 0.00051 and abs(100 * link[0, 1] - 0.679) < 0.001,
        "Mismatch against prior publication",
    )
    codes = np.mean(skill_draws, axis=0)
    m, q, o = np.mean(common, axis=0).T
    qs, os = [
        ratio(
            pooled[:, j, keys.index(("split", "panel", "change_correct"))],
            pooled[:, j, keys.index(("split", "panel", "mass"))],
        )
        for j in range(2)
    ]
    receipt = dict(
        writer_checks_pp=dict(
            both_split=summary(m),
            qwen_both=summary(ratio(q, m)),
            olmo_both=summary(ratio(o, m)),
            paired_among_both=summary(ratio(q - o, m)),
            qwen_minus_olmo_own_splits=summary(qs - os),
        ),
        seed=SEED,
        draws=reps,
        input_digests=archive.digests,
        cohorts=naive,
        rows=len(table),
        transition_recount_max_error=float(np.max(np.abs(original - scalar))),
        linked_pp={k: summary(link[:, j]) for j, k in enumerate(["correct", "wrong", "defer"])},
        label_sensitivity=label_stress(allsource[:, 0], allsource[:, 1]),
        higher_minus_lower_skill_pp={
            name: {
                metric: summary(codes[:, i, j]) for j, metric in enumerate(["spoil", "yield_gap"])
            }
            for i, name in enumerate(["natural", "recovered"])
        },
    )
    return table, receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PRIVATE / "retrospective")
    dest = p.parse_args().out
    check(not dest.exists(), "Choose a new directory")
    rows, stats = run(load(), B)
    dest.mkdir(parents=True, mode=0o700)
    with (dest / "transitions.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "task",
                "writer",
                "level",
                "start",
                "metric",
                "point",
                "lower",
                "upper",
                "undefined_draws",
            )
        )
        writer.writerows(rows)
    (dest / "sensitivity.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(stats["rows"], "aggregate contrasts. Scalar and archived checks passed.")


if __name__ == "__main__":
    main()
