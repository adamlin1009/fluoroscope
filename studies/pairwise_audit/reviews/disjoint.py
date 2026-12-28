"""Independent complement recount. Raw votes, scalar loops, direct enumeration and integer sums."""

from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, product
import json
from math import lcm, isfinite
from .direct import check, panel, TASKS, WRITERS, PRIVATE, UNIT


@cache
def values(rows, drafts, truth):
    # Work in units of 1/432. The shuffle averages all 8 row-wise assignments.
    scores = panel(rows, truth)
    copy = panel((drafts,) * 3, truth)
    yes = 0 if truth else 1
    a, b = (scores[k] for k in ("A", "B"))
    s, t = (j for j, v in enumerate(drafts) if drafts.count(v) == 2)
    indices = list(range(3))
    indices[s], indices[t] = t, s
    avg = 0
    for flip in product((True, False), repeat=3):
        table = tuple(
            tuple(row[i] for i in indices) if left else row
            for row, left in zip(rows, flip, strict=True)
        )
        x = panel(table, truth)
        avg += x["A"][3] - x["B"][3]
    return dict(
        yes=8 * (a[yes] - b[yes]),
        unsafe=8 * (a[3] - b[3]),
        cycle_yes=8 * (scores["B+"][yes] - scores["B-"][yes]),
        copy_yes=8 * (copy["A"][yes] - copy["B"][yes]),
        copy_unsafe=8 * (copy["A"][3] - copy["B"][3]),
        alignment_unsafe=8 * (a[3] - b[3]) - avg,
    )


def observe(row, slots):
    d = tuple(row["drafts"][j] for j in slots)
    if None in d or len(set(d)) != 2:
        return None
    v = tuple(tuple(r[j] for j in slots) for r in row["reads"])
    return v != (d,) * 3, values(v, d, row["label"])


def tally(row, totals):
    for j, k in combinations(range(1, 6), 2):
        left = 0, j, k
        right = tuple(i for i in range(6) if i not in left)
        a = observe(row, left)
        if a is None:
            continue
        b = observe(row, right)
        if b is None:
            continue
        for group in ("natural", "both_depart"):
            if group == "both_depart" and not (a[0] and b[0]):
                continue
            totals[group] += 1
            for metric, x in a[1].items():
                y = b[1][metric]
                totals[group, metric, "mean"] += x + y
                totals[group, metric, "same"] += x * x + y * y
                totals[group, metric, "disjoint"] += x * y
                totals[group, metric, "both_nonzero"] += bool(x * y)
                totals[group, metric, "opposing"] += x * y < 0
                totals[group, metric, "both_positive"] += x > 0 and y > 0


def verify(reports):
    totals = defaultdict(Counter)
    sizes = Counter()
    with (PRIVATE / "joined/decisions.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["corpus"] not in TASKS:
                continue
            key = row["corpus"], row["writer"]
            sizes[key] += 1
            d = totals[key]
            tally(row, d)
    multiple = lcm(*sizes.values())

    @cache
    def pool(scope, tag):
        selected = list(
            product(TASKS if scope == "all" else [scope], WRITERS if tag == "both" else [tag])
        )
        agg = Counter()
        for key in selected:
            for k, v in totals[key].items():
                agg[k] += v * (multiple // sizes[key])
        return agg, len(selected) * multiple * 10

    unit = 8 * UNIT
    checks = 0
    for row in reports["disjoint"]:
        agg, entire = pool(row["scope"], row["writer"])
        s, m, t = (row[k] for k in ("subset", "metric", "term"))
        n = agg[s]
        obs = row["estimate"]
        if t == "double_split":
            true = n / entire
        elif t == "all_screens_product":
            true = agg[s, m, "disjoint"] / (unit**2 * entire)
        elif n == 0:
            check(not isfinite(obs), "Undefined complement ratio")
            continue
        else:
            mean = agg[s, m, "mean"] / (2 * unit * n)
            sq = agg[s, m, "same"] / (2 * unit * unit * n)
            cross = agg[s, m, "disjoint"] / (unit * unit * n)
            true = dict(
                mean=mean,
                same=sq,
                disjoint=cross,
                centered=cross - mean * mean,
                one_half_difference_sq=sq - cross,
            ).get(t, agg[s, m, t] / n)
        check(abs(true - obs) < 2e-12, "Incorrect disjoint product " + t)
        checks += 1
    return checks
