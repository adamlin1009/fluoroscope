"""Reconstruct the named results from generated text, by direct enumeration.

Independent of the fitted estimator and of the Parquet verdict fields. Enumerate
eight display vectors and use fractions to certify the matched-coverage range.
"""

import argparse
import csv
import hashlib
import json
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from consensus_data import PANELS, REFS, VOTES, verified, write


def source(cache, names):
    q = pq.read_table(
        verified(cache, REFS), columns=["id", "prompt", "winner"]
    ).to_pylist()
    data = pq.read_table(
        verified(cache, VOTES),
        columns=["record_id", "raw_response", "panel_judge", "condition_id"],
    ).to_pylist()
    prompts = [
        hashlib.sha256(" ".join(r["prompt"].casefold().split()).encode()).hexdigest()
        for r in q
    ]
    keys = sorted(set(prompts))
    calibration = set(keys[: len(keys) * 2 // 5])
    evidence = {}
    for row in data:
        if row["panel_judge"] not in names:
            continue
        key = (row["record_id"], row["panel_judge"], row["condition_id"].split("_")[0])
        raw = row["raw_response"].lower().strip().split()
        if (
            len(raw) != 2
            or raw[0] not in ("a", "b", "c")
            or raw[1] not in list("12345")
            or key in evidence
        ):
            raise ValueError("Generated response not independently recoverable")
        evidence[key] = raw[0]
    items = []
    for i, r in enumerate(q):
        ref = r["winner"]
        choices = []
        for j in names:
            one = evidence.get((r["id"], j, "original"))
            two = evidence.get((r["id"], j, "swapped"))
            choices.append(
                (
                    {"a": "model_a", "b": "model_b"}.get(one),
                    {"a": "model_b", "b": "model_a"}.get(two),
                )
            )
        answers = [a for pair in choices for a in pair]
        items.append(
            (
                prompts[i] in calibration,
                all(answers),
                len(set(answers)) != 1,
                ref,
                choices,
            )
        )
    return items


def ballot(y, v):
    # Rows for the four order schedules and then the three individuals.
    # Contributions are [answered, correct, accepted, wrong among accepted].
    result = []
    for i, j in product(range(2), repeat=2):
        visits = []
        for flip in range(2):
            responses = [v[0][flip], v[1][(i + flip) % 2], v[2][(j + flip) % 2]]
            if None in responses:
                visits.append([0] * 4)
            else:
                score = responses.count(y)
                visits.append(
                    [1, int(score >= 2), int(score in (0, 3)), int(score == 0)]
                )
        result.append([a + b for a, b in zip(*visits, strict=True)])
    for pair in v:
        k = sum(r is not None for r in pair)
        result.append([k, pair.count(y), k, k - pair.count(y)])
    return result


def vertices(u):
    level = F(sum(map(int, u)), 4)
    out = []
    for i, a in enumerate(u):
        if a == level:
            out.append(tuple(F(j == i) for j in range(4)))
    for i, j in combinations(range(4), 2):
        a, b = int(u[i]), int(u[j])
        if min(a, b) < level < max(a, b):
            v = [F(0)] * 4
            v[i] = (level - b) / (a - b)
            v[j] = 1 - v[i]
            out.append(tuple(v))
    return out


def dot(a, b):
    return sum(x * int(y) for x, y in zip(a, b, strict=True))


def certificate(rows):
    n = len(rows)
    denom = 2 * n
    tallies = rows.sum(0)
    mix = vertices(tallies[:4, 2])
    scores = [dot(w, tallies[:4, 1]) / denom for w in mix]
    a = mix[scores.index(max(scores))]
    b = mix[scores.index(min(scores))]
    per_item = [(dot(a, r[:4, 1]) - dot(b, r[:4, 1])) / 2 for r in rows]
    gross_up = sum((z for z in per_item if z > 0), F(0)) / n
    gross_down = -sum((z for z in per_item if z < 0), F(0)) / n
    span = gross_up - gross_down
    width = max(
        sum(abs(dot(v, r[:4, 1]) - dot(w, r[:4, 1])) for r in rows) / denom
        for v, w in product(mix, repeat=2)
    )
    if (
        dot(a, tallies[:4, 2]) != dot(b, tallies[:4, 2])
        or 2 * (dot(a, tallies[:4, 3]) - dot(b, tallies[:4, 3])) != span * denom
        or span != max(scores) - min(scores)
    ):
        raise ArithmeticError("Exact count certificate failed")
    return {
        "n": n,
        "vertices": len(mix),
        "unanimity_exact": str(dot(a, tallies[:4, 2]) / denom),
        "upper_mix": " ".join(map(str, a)),
        "lower_mix": " ".join(map(str, b)),
        "upper_exact": str(max(scores)),
        "lower_exact": str(min(scores)),
        "corrected_exact": str(gross_up),
        "lost_exact": str(gross_down),
        "span_exact": str(span),
        "label_free_exact": str(width),
        "individual_1": str(F(int(tallies[4, 1]), denom)),
        "individual_2": str(F(int(tallies[5, 1]), denom)),
        "individual_3": str(F(int(tallies[6, 1]), denom)),
    }


def independent_fit(cache, items, name):
    pool = np.flatnonzero([p for p, *_ in items])
    evidence = np.array(
        [
            ballot(y, x) if ok and d and y in ("model_a", "model_b") else [[0] * 4] * 7
            for _, ok, d, y, x in items
        ]
    )[pool]
    with np.load(cache / f"{name}-draws.npz", allow_pickle=False) as saved:
        idx = saved["pilot_positions"]
        fitted = saved["weights"]
    eligible = {i for i, num in enumerate(pool) if items[num][1] and items[num][2]}
    if any(len(set(g)) != 25 or not set(g) <= eligible for g in idx):
        raise ValueError("Invalid audit selection")
    rechecked = []
    for total in evidence[idx].sum(axis=1):
        v = vertices(total[:4, 2])
        pay = [dot(w, total[:4, 1]) for w in v]
        harm = [dot(w, total[:4, 3]) for w in v]
        selected = total[4:, 1]
        best = np.equal(selected, selected.max())
        rechecked.append(
            [
                list(
                    np.mean(
                        [
                            list(map(float, w))
                            for w, z in zip(v, pay, strict=True)
                            if z == max(pay)
                        ],
                        axis=0,
                    )
                )
                + [0.0] * 3,
                list(
                    np.mean(
                        [
                            list(map(float, w))
                            for w, z in zip(v, harm, strict=True)
                            if z == min(harm)
                        ],
                        axis=0,
                    )
                )
                + [0.0] * 3,
                [0.0] * 4 + list(best / best.sum()),
            ]
        )
    np.testing.assert_allclose(rechecked, fitted, rtol=0, atol=1e-12)
    return np.mean(rechecked, axis=0)


def table(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def verify(cache, out):
    certs = []
    fit = json.loads((out / "fit.json").read_bytes())
    policies = table(out / "policies.csv")
    bounds = table(out / "attainable.csv")
    for name, names in PANELS.items():
        if name not in fit or "stop" in fit[name]:
            continue
        items = source(cache, names)
        check = independent_fit(cache, items, name)
        params = fit[name]["weights"]
        np.testing.assert_allclose(
            check,
            [params[k] for k in ("majority_fit", "consensus_fit", "selected")],
            rtol=0,
            atol=1e-12,
        )
        for subset in ("complete", "operational", "all"):
            rows = np.array(
                [
                    ballot(y, v)
                    for p, ok, _, y, v in items
                    if (subset == "all" or not p)
                    and (subset == "operational" or ok)
                    and y in ("model_a", "model_b")
                ]
            )
            if subset != "operational":
                cert = certificate(rows)
                tag = "check" if subset == "complete" else "all"
                (b,) = [r for r in bounds if r["panel"] == name and r["subset"] == tag]
                np.testing.assert_allclose(
                    [float(F(cert["span_exact"])), float(F(cert["label_free_exact"]))],
                    [float(b["hindsight_range"]), float(b["max_range"])],
                    rtol=0,
                    atol=1e-11,
                )
                certs.append({"panel": name, "subset": tag, **cert})
            if subset == "all":
                continue
            for method, w in params.items():
                (result,) = [
                    r
                    for r in policies
                    if r["panel"] == name
                    and r["subset"] == subset
                    and r["policy"] == method
                ]
                answered, correct, accepted, bad = (
                    np.asarray(w) @ rows.sum(0) / (2 * len(rows))
                )
                np.testing.assert_allclose(
                    [
                        len(rows),
                        answered,
                        correct / answered,
                        accepted,
                        1000 * bad,
                        bad / accepted,
                    ],
                    [
                        float(result[k])
                        for k in [
                            "n",
                            "majority_coverage",
                            "majority_accuracy",
                            "unanimity",
                            "wrong_per_1000",
                            "risk",
                        ]
                    ],
                    rtol=0,
                    atol=1e-10,
                )
        print(name, "verified recorded fits and outcomes against raw generations")
    write(out / "certificate.csv", certs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    verify(a.cache, a.out)
