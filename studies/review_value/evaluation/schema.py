"""Validation at the sealed local join. No text, keys or IDs enter report fields."""

import math
from collections import defaultdict

import numpy as np

NEW = ("ruletaker", "scitail", "semtab")
OLD = ("boolq", "tabfact")
WRITERS = ("olmo", "qwen")
RATES = (1, 5, 10, 20, 50, 100)
SEED = 730109
CPU_PRICE = 0.00001754
LEAVES = ("calls", "input", "output", "cached", "seconds", "usd")
RAW = {"risk_same_penalty", "value_raw", "panel_failure_raw"}
NAMES = (
    RAW
    | {
        "risk",
        "value",
        "correction",
        "harm",
        "lost",
        "wrong",
        "defer",
        "component_value",
        "lexical",
        "semantic",
        "rescue_only",
        "srr",
        "srr_adjusted",
    }
    | {
        f"{head}_{ablation}"
        for head in ("risk", "value")
        for ablation in ("boost", "votes", "no_vote", "no_semantic", "no_source", "question")
    }
)


def number(x, floor=0, ceiling=math.inf):
    return type(x) in (int, float) and math.isfinite(x) and floor <= x <= ceiling


def _leaf(vote, work, skip, old):
    if vote is not None and (type(vote) is not int or vote not in (0, 1)):
        raise ValueError("Verdicts must be integer bits or null")
    if not isinstance(work, dict) or any(
        not number(work.get(k)) or (k in LEAVES[:4] and type(work[k]) is not int) for k in LEAVES
    ):
        raise ValueError("Malformed call ledger")
    if work["cached"] > work["input"]:
        raise ValueError("Cache exceeds logical input")
    if skip:
        if vote is not None or any(work[k] for k in LEAVES):
            raise ValueError("Missing writer has review or cost")
    elif not work["calls"]:
        raise ValueError("Missing cost of required call")
    if old:
        v, bill = old
        if v is not None or work["calls"] == bill["calls"]:
            if vote != v or any(work[k] != bill[k] for k in LEAVES):
                raise ValueError("Recovery altered a valid verdict or changed an unextended chain")
        if any(work[k] < bill[k] for k in LEAVES):
            raise ValueError("Recovery cost must include the original chain")


def _grid(row, name, shape, recovery=None):
    def arrays(k):
        a = np.asarray(row[k], dtype=object)
        b = np.asarray(row["cost"][k], dtype=object)
        if a.shape != shape or b.shape != shape:
            raise ValueError(f"Wrong shape for {k}")
        return a, b

    votes, bills = arrays(name)
    if recovery:
        rv, rb = arrays(recovery)
    for i, (v, cost) in enumerate(zip(votes.flat, bills.flat, strict=True)):
        skip = name in ("reads", "fourth") and row["drafts"][i % 6] is None
        _leaf(v, cost, skip, None)
        if recovery:
            _leaf(rv.flat[i], rb.flat[i], skip, (v, cost))


def _prediction(row):
    valid = None not in row["drafts"][:3]
    p = row.get("pred")
    confidence = row.get("confidence")
    if confidence is not None and not number(confidence, -math.inf):
        raise ValueError("Non-finite confidence")
    cpu = row.get("feature_s", 0 if not valid else None)
    wall = row.get("feature_wall_s", cpu)
    if not number(cpu) or not number(wall):
        raise ValueError("Missing or invalid feature timing")
    if not valid:
        if p is not None or cpu or wall or confidence is not None:
            raise ValueError("Invalid triple must have no prediction, timing or confidence")
        return None
    if not isinstance(p, dict) or not {"risk", "value"} <= p.keys() <= NAMES:
        raise ValueError("Missing or unregistered predictions")
    for name, score in p.items():
        signed = name.startswith(("value", "srr")) or name == "component_value"
        if name in RAW:
            if not number(score, -math.inf):
                raise ValueError("Non-finite raw score")
        elif not number(score, -1 if signed else 0, 1):
            raise ValueError("Malformed score")
    if (
        RAW <= p.keys()
        and abs(p["risk_same_penalty"] - p["value_raw"] - p["panel_failure_raw"]) > 1e-10
    ):
        raise ValueError("Raw prediction decomposition failed")
    return frozenset(p)


def validate(rows):
    """Check pairings before constructing matched subsets or using any scores."""
    items = defaultdict(dict)
    groups = {}
    axes = None
    for r in rows:
        i, c, g, w = (r[k] for k in ("id", "corpus", "group", "writer"))
        if any(not isinstance(x, str) or not x.strip() for x in (i, c, g, w)):
            raise ValueError("Empty or invalid identifiers")
        if c not in (*NEW, *OLD, "stints") or w not in WRITERS:
            raise ValueError("Unexpected task or writer")
        family = r["family"] if c == "stints" else ""
        if c == "stints" and (not isinstance(family, str) or not family.strip()):
            raise ValueError("Missing synthetic family")
        if type(r["label"]) is not int or r["label"] not in (0, 1):
            raise ValueError("Invalid reference")
        if w in items[i] or groups.setdefault(g, (c, family)) != (c, family):
            raise ValueError("Repeated row or group spans tasks or families")
        _grid(r, "drafts", (6,))
        _grid(r, "reads", (3, 6), "recovered")
        _grid(r, "blind", (3,), "blind_recovered")
        _grid(r, "solo", (), "solo_recovered")
        if r["fourth"] is not None:
            _grid(r, "fourth", (6,), "fourth_recovered")
        elif any(
            r[k] is not None or r["cost"].get(k) is not None for k in ("fourth", "fourth_recovered")
        ):
            raise ValueError("Unexpected fourth-reader fields")
        names = _prediction(r)
        if names is not None:
            if axes is not None and axes != names:
                raise ValueError("Inconsistent prediction family")
            axes = names
        items[i][w] = r

    if not items:
        raise ValueError("Empty input")
    by = defaultdict(lambda: defaultdict(list))
    common = ("blind", "solo", "blind_recovered", "solo_recovered")
    for pair in items.values():
        if set(pair) != set(WRITERS):
            raise ValueError("Missing paired writer")
        a, b = (pair[w] for w in WRITERS)
        if (
            any(a[k] != b[k] for k in ("label", "group", *common))
            or any(a["cost"][k] != b["cost"][k] for k in common)
            or (a["fourth"] is None) != (b["fourth"] is None)
        ):
            raise ValueError("Inconsistent shared item")
        by[a["corpus"]][a["group"]].append(pair)

    ordered = {}
    for c, group in sorted(by.items()):
        if len(group) < 2:
            raise ValueError("Need at least two independent sources per task")
        ordered[c] = []
        for _g, pairs in sorted(group.items(), key=lambda x: (groups[x[0]][1], x[0])):
            if len(pairs) != (3 if c == "stints" else 1):
                raise ValueError("Wrong number of worlds per source")
            if len({p["olmo"]["fourth"] is None for p in pairs}) != 1:
                raise ValueError("Fourth-reader subset must preserve whole sources")
            ordered[c].extend(sorted(pairs, key=lambda p: p["olmo"]["id"]))
    return ordered, sorted(axes or {"value", "risk"})
