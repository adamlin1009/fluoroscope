"""Finite population correction estimators. Synthetic tests call estimate without study files."""

from collections import Counter, defaultdict
import json
import math
from statistics import mean, variance

from studies.review_value.human.forms import compact, digest
from studies.review_value.human.workflow import store
from .archive import BANK, OLD, check, records, sha


def outcomes(c, y):
    check(y in (0, 1), "Binary reading required")
    q = {}
    for policy, counts in [("C", c.alone), ("D", c.visible)]:
        for metric, j in (("correct", y), ("wrong", 1 - y), ("deferred", 2)):
            q[policy + "_" + metric] = counts[j] / 240
    for k in ("correct", "wrong", "deferred"):
        q["D_minus_C_" + k] = q["D_" + k] - q["C_" + k]
    return q


def contribution(c, gold, y):
    d = outcomes(c, y)
    d["different_reference"] = float(y != gold)
    return d


def moment_report(strata, known):
    """Design SE and conservative marginal 95% sampling limits by Chebyshev.

    strata supplies population size, weight, sampled values and sum of squared
    *population* envelopes. The last bound does not estimate rater variation.
    """
    value = known
    v = upper = 0.0
    for N, W, x, ss in strata:
        n = len(x)
        check(0 < n <= N and (n == N or n > 1), "Missing stratum or singleton sample")
        value += W * mean(x)
        if n < N:
            scale = W**2 * (1 - n / N) / n
            v += scale * variance(x)
            upper += scale * ss / (N - 1)
    r = math.sqrt(upper / 0.05)
    return dict(estimate=value, design_se=math.sqrt(v), conservative_95=[value - r, value + r])


def estimate(pop, sample, labels, readings):
    """Ground truth is shared across all 240 opportunities on a sampled input."""
    check(
        {c.uid for c in pop} == set(labels) and len(pop) == len(labels), "Reference census mismatch"
    )
    check(
        {c.uid for c in sample} == set(readings) and len(readings) == len(sample), "Missing reading"
    )
    check(all(labels[c.uid] in (0, 1) for c in pop), "Missing historical reference")
    groups = defaultdict(list)
    sizes = Counter(c.task for c in pop)
    seen = {c.uid for c in sample}
    check(seen <= set(labels), "Unknown case")
    for c in pop:
        groups[c.key].append(c)
    totals = defaultdict(float)
    stats = defaultdict(list)
    counts = {}
    for key, units in sorted(groups.items()):
        N = len(units)
        W = N / len(sizes) / sizes[key[0]]
        observed = defaultdict(list)
        bounds = Counter()
        subsample = []
        for c in units:
            y = labels[c.uid]
            old = contribution(c, y, y)
            alt = contribution(c, y, 1 - y)
            for k, z in old.items():
                totals[k] += W * z / N
                bounds[k] += (alt[k] - z) ** 2
            if c.uid not in seen:
                continue
            a = readings[c.uid]
            subsample.append(a)
            for role in ("first", "second", "adjudicated"):
                ans = a["answer"] if role == "adjudicated" else a[role][0]
                check(
                    ans in ("YES", "NO") or (ans is None and role == "adjudicated"),
                    "Missing forced answer",
                )
                for k, z in old.items():
                    d = alt[k] - z
                    choices = [0, d] if ans is None else [d if (ans == "YES") != bool(y) else 0.0]
                    observed[role + ".low." + k].append(min(choices))
                    observed[role + ".high." + k].append(max(choices))
            for name, flag in dict(
                agreement=a["first"][0] == a["second"][0],
                referral=a["status"] != "agreement",
                unresolved=a["answer"] is None,
                ambiguity=a["first"][1] != "clear" or a["second"][1] != "clear",
            ).items():
                observed[name].append(int(flag))
        check(subsample, "An entire stratum was omitted")
        for k, x in observed.items():
            metric = k.split(".")[-1]
            stats[k].append((N, W, x, bounds.get(metric, N)))
        counts["/".join(key)] = dict(
            N=N,
            n=len(subsample),
            pi=len(subsample) / N,
            decisions=dict(Counter(a["first"][0] + "_" + a["second"][0] for a in subsample)),
            first=dict(Counter(a["first"][1] for a in subsample)),
            second=dict(Counter(a["second"][1] for a in subsample)),
            status=dict(Counter(a["status"] for a in subsample)),
        )
    out = {k: moment_report(cells, totals.get(k.split(".")[-1], 0.0)) for k, cells in stats.items()}
    return dict(
        strata=counts,
        reference=dict(totals),
        human=out,
        units="Fractions per original input. Separate endpoints for unresolved. Conservative intervals untruncated.",
    )


def after_seal(root, pop, sample, proof):
    """Called only after a complete byte-for-byte reconstruction of all returns."""
    locked = (root / "coordinator/dispositions.json").read_bytes()
    check(digest(locked) == proof["sha256"], "Disposition lock changed")
    inputs = json.loads(locked)["results"]
    gold_path = BANK / "joined/decisions.jsonl"
    join = json.loads((OLD / "results/manifest.json").read_bytes())["join"]
    check(sha(gold_path) == join["files"]["decisions"], "Historical reference mismatch")
    labels = {}
    for row in records(gold_path):
        if row["corpus"] == "stints":
            continue
        check(labels.setdefault(row["id"], row["label"]) == row["label"], "Two labels on one input")
    result = estimate(pop, sample, labels, inputs)
    check(
        abs(100 * result["reference"]["D_minus_C_correct"] + 0.046188860752) < 1e-8,
        "Wrong population or task weights",
    )
    path = root / "coordinator/analysis.json"
    data = compact(dict(seal=proof, **result))
    store(path, data, True)
    return {"historical_report_sha256": digest(data), "inputs": len(pop), "sample": len(sample)}
