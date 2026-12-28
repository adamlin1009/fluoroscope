"""End-to-end label-free audit of the X1 contrasts from aligned pair histograms.

Runs after input receipts have been verified. No text, ID or question-level
outcome is emitted. We keep the original 20 starts and both writers linked.
"""

from collections import Counter, defaultdict
from functools import cache
from itertools import combinations
from math import lcm
from .audit import aligned, reconstruct
from .design import require
from .estimates import PUBLIC, WRITERS
from studies.draft_visibility.archive import records, BANK


@cache
def unknown(grid):
    """Wrong if label is YES, wrong if label is NO, expressed in eighteenths."""
    counts = reconstruct(aligned(grid))
    return tuple(k * counts[name][i] for name, k in (("A", 2), ("B", 1)) for i in (0, 13))


def bounds(cases, budgets=(0,)):
    """cases yields (task, opaque input key, writer, draft verdicts, recorded reader verdicts)."""
    units = {}
    used = Counter()
    signatures = set()
    opportunities = defaultdict(int)
    for task, key, writer, drafts, reads in cases:
        if task not in PUBLIC:
            continue
        require(writer in WRITERS, "Unknown writer")
        used[task, key, writer] += 1
        summary = units.setdefault((task, key), [0] * 4)
        for ix in combinations(range(6), 3):
            if {drafts[i] for i in ix} != {0, 1}:
                continue
            grid = tuple(tuple(reader[i] for i in ix) for reader in reads)
            signatures.add(aligned(grid))
            for k, v in enumerate(unknown(grid)):
                summary[k] += v
            opportunities[task] += 1
    size = Counter(t for t, _ in units)
    require(
        set(size) == set(PUBLIC) and all(used[t, key, w] == 1 for t, key in units for w in WRITERS),
        "Unpaired questions",
    )
    mult = lcm(*size.values())
    base = sum(opportunities[t] * (mult // n) * 18 for t, n in size.items())
    require(base > 0, "Missing triggers")
    rows = []
    for arm in ("A", "B", "A_minus_B"):
        low = high = 0
        widths = []
        for (t, _), (x, y, u, v) in units.items():
            a, b = {"A": (x, y), "B": (u, v), "A_minus_B": (x - u, y - v)}[arm]
            weight = mult // size[t]
            low += min(a, b) * weight
            high += max(a, b) * weight
            widths.append(abs(a - b) * weight)
        require(high - low == sum(widths), "Inconsistent unknown label interval")
        leftover = high - low
        ordered = sorted(widths, reverse=True)
        for k in range(len(widths) + 1):
            if k in budgets or leftover == 0:
                rows.append(
                    dict(
                        arm=arm,
                        questions=len(units),
                        starts=sum(opportunities.values()),
                        pair_signatures=len(signatures),
                        resolved=k,
                        remaining_width=leftover / base,
                        minimum=low / base if k == 0 else None,
                        maximum=high / base if k == 0 else None,
                    )
                )
            if not leftover:
                break
            leftover -= ordered[k]
    return rows


def audit(annotations):
    known = {r["resolved"]: r["remaining_width"] for r in annotations}
    cases = (
        (r["corpus"], r["id"], r["writer"], r["drafts"], r["reads"])
        for r in records(BANK / "joined/decisions.jsonl")
    )
    rows = bounds(cases, known)
    check = [r for r in rows if r["arm"] == "A_minus_B" and r["resolved"] in known]
    require(
        len(check) == len(known)
        and all(abs(r["remaining_width"] - known[r["resolved"]]) < 1e-12 for r in check),
        "Raw unlabeled and relabeled audits disagree",
    )
    return rows
