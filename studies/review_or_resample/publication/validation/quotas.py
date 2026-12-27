"""Rebuild whole-sample draws by expanding source groups and sorting explicit lists."""

import collections
import random
import itertools
import math
import numpy as np
from .assignments import decision, events
from studies.review_or_resample.publication import external as e

rng = random.Random(881429)
rates = (1, 5, 10, 20, 50, 100)
methods = ("value", "risk", "split_first", "random")
primary = ("correct", "wrong", "deferred")
fields = (
    *primary,
    "corrected",
    "spoiled",
    "lost_to_deferral",
    "unanimous_corrected",
    "unanimous_spoiled",
    "unanimous_lost",
    "reviewed",
)


def make(sizes, length, kind):
    starts = []
    reads = []
    labels = []
    for g, size in enumerate(sizes):
        for _a in range(size):
            i = len(starts)
            uid = str(29 * i % 1731)
            bank = [rng.randrange(2) for _ in range(length)]
            if kind == "invalid" or (kind == "mixed" and (i == 0 or (i % 4 == 2))):
                bank[rng.randrange(3)] = None
            if kind == "mixed" and i % 5 == 4 and length == 6:
                bank[rng.randrange(3, 6)] = None
            if kind == "sparse" and g != 0:
                bank[1] = None
            if kind == "ties":
                bank[:3] = [0, 0, 0]

            def score(name, bank=bank):
                return (
                    (
                        0
                        if kind == "ties"
                        else rng.choice(
                            [0, 0, 0.1, 0.3, 1]
                            if name == "risk"
                            else [-1, -0.5, -0.5, 0.2, 0.2, 0.9]
                        )
                    )
                    if None not in bank[:3]
                    else None
                )

            starts.append(
                dict(
                    id=uid,
                    group="grp" + str(g),
                    drafts=bank[:3],
                    risk=score("risk"),
                    value=score("value"),
                )
            )
            panel = [
                [None if x is None else rng.choice([0, 0, 0, 1, 1, 1, None]) for x in bank]
                for j in range(3)
            ]
            reads.append(dict(id=uid, additional=bank[3:], reads=panel))
            labels.append(dict(id=uid, label=rng.randrange(2)))
    return starts, reads, labels


def item(row, obs, key):
    bank = row["drafts"] + obs["additional"]
    panel = obs["reads"]
    truth = key["label"]
    first = []
    long = []
    for i, j, k in itertools.permutations(range(len(bank)), 3):
        review = decision((panel[0][i], panel[1][j], panel[2][k]), truth)
        start = (bank[i], bank[j], bank[k])
        if {i, j, k} == {0, 1, 2}:
            first.append(review)
        if set(start) == {0, 1}:
            long.append((*review, *decision(bank, truth)))
        else:
            long.append(decision(start, truth) * 2)
    p = np.mean(first, axis=0).tolist()
    values = events(bank, truth, p)
    return {
        "base": values[:3],
        "valid": values[3],
        "split_first": int(values[4]),
        "risk": row["risk"],
        "value": row["value"],
        "random": 0,
        "group": row["group"],
        "changes": values[5:],
        "long": np.mean(long, axis=0).tolist(),
    }


def probs(batch, method, q):
    scores = [b[method] for b in batch if b["valid"]]
    counted = collections.Counter(scores)
    left = len(scores) * q
    probs = {}
    for s in sorted(counted, reverse=True):
        count = 100 * counted[s]
        probs[s] = min(count, max(0, left)) / count
        left -= count
    return [probs[b[method]] if b["valid"] else 0 for b in batch]


def ci(point, dist):
    order = sorted(dist)
    n = len(dist)
    endpoints = [point]
    for p in (0.025, 0.975):
        z = p * (n - 1)
        fl = math.floor(z)
        frac = z - fl
        endpoints.append(order[fl] * (1 - frac) + order[math.ceil(z)] * frac)
    return endpoints


def compare(actual, truth):
    errors = []

    def match(a, x):
        if type(x) is dict:
            assert a.keys() == x.keys(), (a.keys(), x.keys())
            for k, v in x.items():
                match(a[k], v)
        elif type(x) is list:
            for v, w in zip(a, x, strict=True):
                match(v, w)
        else:
            assert abs(a - x) < 1e-9, (a, x)
            errors.append(abs(a - x))

    actual.pop("interpretation")
    match(actual, truth)
    return len(errors), max(errors)


def check(sizes, length, kind, reps, seed):
    data = make(sizes, length, kind)
    items = [item(*parts) for parts in zip(*data, strict=False)]
    for part in data:
        rng.shuffle(part)
    actual = e.estimate(*data, reps=reps, seed=seed)
    groups = collections.defaultdict(list)
    for row in items:
        groups[row["group"]].append(row)
    groups = [groups[k] for k in sorted(groups)]
    n = len(groups)
    draws = np.random.default_rng(seed).multinomial(n, [1 / n] * n, size=reps)
    batches = [items] + [
        [item for g, count in zip(groups, draw, strict=True) for k in range(count) for item in g]
        for draw in draws
    ]
    truth = dict(
        inputs=len(items),
        source_groups=n,
        valid=sum(b["valid"] for b in items),
        split=sum(b["split_first"] for b in items),
        seed=seed,
        replicates=reps,
        first_three_per_1000=dict(
            zip(primary, np.mean([b["base"] for b in items], axis=0) * 1000, strict=False)
        ),
        route_per_1000={},
    )
    if length == 6:
        mean = np.mean([b["long"] for b in items], axis=0) * 1000
        truth["all_starts_per_1000"] = {
            "review": dict(zip(primary, mean[:3], strict=False)),
            "sample6": dict(zip(primary, mean[3:], strict=False)),
        }
        delta = [
            100 * sum(b["long"][0] - b["long"][3] for b in sample) / len(sample)
            for sample in batches
        ]
        truth["review_minus_sample6_pp"] = ci(delta[0], delta[1:])
    no_valid = sum(all(not b["valid"] for b in batch) for batch in batches[1:])
    for q in rates:
        output = {}
        gain = {}
        for method in methods:
            values = []
            for j, sample in enumerate(batches):
                p = probs(sample, method, q)
                if j == 0:
                    mass = []
                    for idx in range(len(fields)):
                        mass.append(
                            1000
                            * sum(
                                prob * b["changes"][idx] + (b["base"][idx] if idx < 3 else 0)
                                for b, prob in zip(sample, p, strict=False)
                            )
                            / len(sample)
                        )
                    output[method] = dict(zip(fields, mass, strict=False))
                values.append(
                    100
                    * sum(prob * b["changes"][0] for b, prob in zip(sample, p, strict=False))
                    / len(sample)
                )
            output[method]["gain_pp"] = ci(values[0], values[1:])
            gain[method] = values
        paired = [a - b for a, b in zip(gain["value"], gain["risk"], strict=False)]
        output["value_minus_risk_pp"] = ci(paired[0], paired[1:])
        truth["route_per_1000"][str(q)] = output
    checks, error = compare(actual, truth)
    print(
        dict(
            kind=kind,
            length=length,
            groups=n,
            reps=reps,
            no_valid_reps=no_valid,
            valid=truth["valid"],
            split=truth["split"],
            checks=checks,
            err=error,
        ),
        flush=True,
    )
    return checks, error, no_valid


if __name__ == "__main__":
    stats = []
    for sizes, kind, reps in [
        ([1, 4, 2, 3, 6, 2], "mixed", 10000),
        ([1, 2, 3, 8], "sparse", 385),
        ([4, 3, 1], "invalid", 257),
        ([4, 3, 1], "ties", 128),
        ([1], "valid", 1),
        ([1, 7, 2, 8, 3, 4, 2, 1, 3, 4, 5, 2], "valid", 129),
    ]:
        for length in (6, 3):
            stats.append(check(sizes, length, kind, reps, 730109))
    print(
        "total",
        sum(s[0] for s in stats),
        "worst",
        max(s[1] for s in stats),
        "all_invalid_reps",
        sum(s[2] for s in stats),
    )
