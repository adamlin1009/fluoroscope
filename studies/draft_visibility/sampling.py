"""Historical human audit. Only unlabelled, sealed projections enter the sampling frame."""

import math
import json
from collections import defaultdict, Counter
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from studies.review_or_resample.analysis import PUBLIC, WRITERS
from studies.review_or_resample.reference.six_draw import encode

from .archive import BANK, OLD, check, fingerprint, panel, records, sha
from .transitions import ROUTES

SEED = 731202
TARGET = 450


@dataclass(frozen=True)
class Unit:
    uid: str
    group: str
    task: str
    text: str
    # Output mass in 240ths, in NO, YES, defer order. C then D.
    alone: tuple
    visible: tuple
    splits: int
    switches: int
    changes: int

    @property
    def swing(self):
        return abs((self.visible[1] - self.alone[1]) - (self.visible[0] - self.alone[0]))

    @property
    def stratum(self):
        if not self.splits:
            return "no_split"
        if not self.changes:
            return "unchanged"
        kind = "flip" if self.switches else "issuance"
        return kind + ("_low" if self.swing <= 60 else "_mid" if self.swing <= 180 else "_high")

    @property
    def key(self):
        return (self.task, self.stratum)


def project(rows):
    def binary(k, shape):
        z = encode(rows, k, shape)
        return np.where(z < 0, 2, z)

    w = binary("drafts", (6,))
    r = binary("reads", (3, 6))
    b = binary("blind", (3,))
    assigned = w[:, ROUTES]
    a = panel(assigned)
    split = (a < 2) & (assigned.min(-1) != assigned.max(-1))
    c = np.where(split, panel(b)[:, None, None], a)
    d = np.where(split, panel(np.stack([r[:, j, ROUTES[:, :, j]] for j in range(3)], axis=-1)), a)

    def count(v):
        return v.sum((1, 2))

    return np.column_stack(
        [
            *[count(v == k) for v in (c, d) for k in range(3)],
            count(split),
            count((c != d) & (c != 2) & (d != 2)),
            count(c != d),
        ]
    )


def frame():
    spec = json.loads((OLD / "manifests/selection.json").read_bytes())
    joint = json.loads((OLD / "predictions/joint.json").read_bytes())["projection"]
    roster = BANK / "population/roster.jsonl"
    projection = BANK / "projection/decisions.jsonl"
    check(
        sha(roster) == spec["selected"] and sha(projection) == joint["decisions"],
        "Roster or projection changed",
    )
    cases = {x["id"]: x for x in records(roster) if x["corpus"] in PUBLIC}
    ballots = defaultdict(dict)
    for x in records(projection):
        if x["corpus"] == "stints":
            continue
        uid = x["id"]
        check("label" not in x and "target" not in x, "No labels in sampling")
        check(x["writer"] not in ballots[uid], "Duplicate writer")
        check(all(x[k] == cases[uid][k] for k in ("group", "corpus")), "Source mismatch")
        ballots[uid][x["writer"]] = {k: x[k] for k in ("drafts", "reads", "blind")}
    check(
        set(ballots) == set(cases) and all(set(v) == set(WRITERS) for v in ballots.values()),
        "Writer pair missing",
    )
    check(
        len(cases) == len({x["group"] for x in cases.values()}) == 7647,
        "Wrong historical population",
    )
    check(
        all(record["qwen"]["blind"] == record["olmo"]["blind"] for record in ballots.values()),
        "Unaided votes differ",
    )
    ids = sorted(cases)
    units = []
    for start in range(0, len(cases), 500):
        section = ids[start : start + 500]
        counts = sum(project([ballots[i][w] for i in section]) for w in WRITERS)
        for i, z in zip(section, counts.tolist(), strict=True):
            a = cases[i]
            check(
                sum(z[:3]) == sum(z[3:6]) == 240 and 0 <= z[7] <= z[8] <= z[6] <= 240,
                "Inconsistent transitions",
            )
            units.append(
                Unit(i, a["group"], a["corpus"], a["task"], tuple(z[:3]), tuple(z[3:6]), *z[6:])
            )
    return units


def order(cases, namespace):
    return sorted(cases, key=lambda c: (fingerprint([SEED, namespace, c.uid]), c.uid))


def allocate(population, n=TARGET):
    """Exact greedy minimization of a separable bounded-variance proxy."""
    sizes = Counter(c.task for c in population)
    strata = defaultdict(list)
    for c in population:
        strata[c.key].append(c)
    counts = {key: min(10, len(group)) for key, group in strata.items()}
    check(sum(counts.values()) <= n <= len(population), "Infeasible sample size")
    importance = {}
    for key, g in strata.items():
        N = len(g)
        weight = Fraction(N, sizes[key[0]] * len(sizes))
        bound = Fraction(max(c.swing for c in g), 240)
        importance[key] = weight**2 * bound**2 * Fraction(N, max(1, N - 1))
    while sum(counts.values()) < n:
        candidates = [k for k, size in counts.items() if size < len(strata[k])]
        best = min(candidates, key=lambda k: (-importance[k] / (counts[k] * (counts[k] + 1)), k))
        counts[best] += 1
    sample = []
    design = []
    for key, group in sorted(strata.items()):
        m = counts[key]
        chosen = order(group, "sample")[:m]
        sample.extend(chosen)
        N = len(group)
        design.append(
            dict(
                task=key[0],
                stratum=key[1],
                N=N,
                n=m,
                pi=m / N,
                weight=N / m,
                max_swing=max(c.swing for c in group) / 240,
                roster_share=N / (len(sizes) * sizes[key[0]]),
            )
        )
    total = len(population)
    # For SRS the per-source summand before averaging is total*g/(5*N_task).
    worst = max(c.swing * total / (len(sizes) * sizes[c.task] * 240) for c in population)
    se_srs = math.sqrt((1 - n / total) * total / (total - 1) * worst**2 / n)
    se_design = math.sqrt(
        sum(float(v) * (1 - counts[k] / len(strata[k])) / counts[k] for k, v in importance.items())
    )
    tighter_srs = math.sqrt(
        (1 - n / total)
        * sum((c.swing * total / (len(sizes) * sizes[c.task] * 240)) ** 2 for c in population)
        / (total - 1)
        / n
    )
    tighter_design = math.sqrt(
        sum(
            (len(g) / len(sizes) / sizes[k[0]]) ** 2
            * (1 - counts[k] / len(g))
            / counts[k]
            * sum((c.swing / 240) ** 2 for c in g)
            / max(len(g) - 1, 1)
            for k, g in strata.items()
        )
    )
    return sample, dict(
        seed=SEED,
        inputs=total,
        selected=n,
        strata=design,
        square_envelope_se_bound_pp=dict(stratified=100 * tighter_design, srs=100 * tighter_srs),
        conservative_se_bound_pp=dict(stratified=100 * se_design, srs=100 * se_srs),
    )


if __name__ == "__main__":
    cases, meta = allocate(frame())
    print(json.dumps(meta, indent=2))
