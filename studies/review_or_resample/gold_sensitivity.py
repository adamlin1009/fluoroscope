"""Exact sensitivity of both primary point contrasts to binary reference errors.

Local aggregate analysis on a sealed, validated join. Reversing one reference
exchanges correct and wrong mass under *both* policies. The same reversal must
apply to all assignments and writers on the source. Scores and actions are fixed.
"""

import math
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, groupby, permutations

TRANSFER = ("ruletaker", "scitail", "semtab")
PUBLISHED = (*TRANSFER, "boolq", "tabfact")
WRITERS = ("olmo", "qwen")
TRIPLES = tuple(combinations(range(6), 3))


def _bit(x):
    return type(x) is int and x in (0, 1)


def _paired(rows):
    """Check the fields needed here. Full ledger and roster checks run separately."""
    tasks, ids = defaultdict(dict), {}
    groups = {}
    for row in rows:
        c = row["corpus"]
        if c == "stints":
            continue
        g, i, w = (row[k] for k in ("group", "id", "writer"))
        if c not in PUBLISHED or w not in WRITERS or not _bit(row["label"]):
            raise ValueError("Invalid task, writer or binary reference")
        if not all(isinstance(s, str) and s.strip() for s in (g, i)):
            raise ValueError("Invalid source identifier")
        if groups.setdefault(g, (c, i)) != (c, i) or ids.setdefault(i, g) != g:
            raise ValueError("Expected one item per published source")
        pair = tasks[c].setdefault(g, {})
        if w in pair:
            raise ValueError("Duplicate writer")
        drafts, reads = row["drafts"], row["reads"]
        if len(reads) != 3 or any(
            len(a) != 6 or any(v is not None and not _bit(v) for v in a) for a in (drafts, *reads)
        ):
            raise ValueError("Invalid draft or reader votes")
        if any(d is None and r[j] is not None for r in reads for j, d in enumerate(drafts)):
            raise ValueError("Review of a missing draft")
        pair[w] = row
    for task in tasks.values():
        for pair in task.values():
            if pair.keys() != set(WRITERS) or pair["olmo"]["label"] != pair["qwen"]["label"]:
                raise ValueError("Both writers must share each reference")
    return tasks


def _panel(reads, triple):
    """Issued NO and YES counts out of six equiprobable assignments."""
    counts = [0, 0]
    for a, b, c in permutations(triple):
        votes = (reads[0][a], reads[1][b], reads[2][c])
        if None not in votes:
            counts[int(sum(votes) >= 2)] += 1
    return counts


def _expansion(task):
    # Integer counts in 20 x 6 units per writer, including half mass for ties.
    denominator = len(task) * len(WRITERS) * len(TRIPLES) * 6
    for pair in task.values():
        delta = [0, 0]
        for row in pair.values():
            drafts = row["drafts"]
            six = [0, 0]
            if None not in drafts:
                total = sum(drafts)
                six = [3, 3] if total == 3 else [6 * (total < 3), 6 * (total > 3)]
            for t in TRIPLES:
                if {drafts[j] for j in t} == {0, 1}:
                    panel = _panel(row["reads"], t)
                    for y in (0, 1):
                        delta[y] += panel[y] - six[y]
        y = pair["olmo"]["label"]
        yield Fraction(delta[y], denominator), Fraction(delta[1 - y], denominator)


def _top_tenth(rows, head):
    """Exact fractional ranks within a single corpus of eligible OLMo rows."""
    scores = []
    for row in rows:
        pred = row.get("pred")
        if None in row["drafts"][:3]:
            if pred is not None:
                raise ValueError("Invalid triple has a prediction")
            continue
        score = pred.get(head) if isinstance(pred, dict) else None
        if (
            type(score) not in (int, float)
            or not math.isfinite(score)
            or not (-1 if head == "value" else 0) <= score <= 1
        ):
            raise ValueError("Missing or invalid prediction")
        scores.append((score, row["group"]))
    remaining = Fraction(len(scores), 10)
    result = {}
    for _, tied in groupby(sorted(scores, reverse=True), key=lambda x: x[0]):
        group = list(tied)
        share = min(Fraction(1), remaining / len(group))
        result.update((g, share) for _, g in group)
        remaining -= share * len(group)
        if not remaining:
            break
    return result


def _transfer(task):
    rows = [pair["olmo"] for pair in task.values()]
    value, risk = (_top_tenth(rows, head) for head in ("value", "risk"))
    for row in rows:
        g, y = row["group"], row["label"]
        weight = value.get(g, 0) - risk.get(g, 0)
        if not weight:
            yield Fraction(), Fraction()
            continue
        delta = _panel(row["reads"], (0, 1, 2))
        delta[int(sum(row["drafts"][:3]) >= 2)] -= 6
        scale = weight / (6 * len(rows))
        yield scale * delta[y], scale * delta[1 - y]


def _fewest(point, shifts):
    if not point:
        return 0
    sign = 1 if point > 0 else -1
    total = abs(point)
    for k, shift in enumerate(sorted(shifts, reverse=sign < 0), 1):
        if sign * shift >= 0:
            break
        total += sign * shift
        if total <= 0:
            return k
    return None  # Differential coverage can preserve a sign under every relabeling.


def _summarize(tasks, required, scorer):
    missing = sorted(set(required) - tasks.keys())
    if missing:
        return {"missing_corpora": missing}
    # Delay the common equal-task factor until display. Sort sources globally
    # after applying inverse corpus sizes, before any floating-point conversion.
    points = [pair for c in required for pair in scorer(tasks[c])]
    point, wrong = (sum(column) for column in zip(*points, strict=True))
    shifts = sorted(w - c for c, w in points)

    def pp(x):
        return float(100 * x / len(required))

    limits = {}
    for k in (1, 5, 10, len(shifts)):
        low = point + sum(x for x in shifts[:k] if x < 0)
        high = point + sum(x for x in shifts[-k:] if x > 0)
        limits[str(k)] = [pp(low), pp(high)]
    return {
        "sources": len(points),
        "label_sensitive_sources": sum(x != 0 for x in shifts),
        "correct_pp": pp(point),
        "wrong_pp": pp(wrong),
        "defer_pp": pp(-point - wrong),
        "fewest_flips_to_null": _fewest(point, shifts),
        "up_to_k_flips_correct_pp": limits,
    }


def analyze(rows):
    """Return only aggregate diagnostics for the two prespecified comparisons."""
    tasks = _paired(rows)
    return {
        "interpretation": (
            "Extrema over at most k source label reversals, holding all routes fixed. "
            "Fewest flips to reach or cross zero is 0 for a tie and null if impossible. "
            "These are finite sensitivities, not confidence bounds or inferred error rates."
        ),
        "review_minus_sample6": _summarize(tasks, PUBLISHED, _expansion),
        "value_minus_risk": _summarize(tasks, TRANSFER, _transfer),
    }
