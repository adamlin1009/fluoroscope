"""Independent EA1 scalar census and design audit. Run from the repository root.

No EA1 imports, refitting, random draws, network or item-level output.
The six ProEval tables supply the observations. Only after computing the audit
are published aggregate fields used as comparands.
"""

import ast
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from functools import partial
from itertools import pairwise, product
from math import fsum, isclose, sqrt
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SOURCE = Path("artifacts/reviewer/bridge_audit/source")
LOCK = (BASE / "frozen.json").read_bytes()
assert hashlib.sha256(LOCK).hexdigest() == (
    "f630bcd9ed771ee0c54ef56ea92aa4bf4a5557cb8fb5952b11b67efb39daccf9"
)
PARAMS = json.loads(LOCK)
PILOTS = ("strategyqa", "mmlu")
FRESH = ("gsm8k", "svamp", "gqa")
ROSTERS = {
    "development": "gemma3_12b qwen3_32b gpt35_turbo gemini25_flash claude35_haiku gpt_4o",
    "turnover": "claude37_sonnet gpt5 gemini25_pro claude45_sonnet gemini3_pro gpt5_2",
    "composition": "gemma3_27b gpt5_1 claude37_sonnet claude45_opus gemini3_flash gpt5_2",
}
assert {k: v.split() for k, v in ROSTERS.items()} == PARAMS["roles"]
OLD, NEW, LINK, HOLD = (0, 1, 2), (3, 4, 5), (1, 5), (1, 3, 4)
CROSS = list(product(OLD, NEW))
ENDS = [OLD, NEW]
TRIPLES = ENDS + [
    (i, j, k)
    for majority, minority in ((OLD, NEW), (NEW, OLD))
    for i, j in zip(majority, majority[1:] + majority[:1], strict=True)
    for k in minority
]
CYCLIC = ENDS + [t for t in TRIPLES[2:] if t[0] % 3 == t[2] % 3]
REVERSE = CYCLIC[:5] + [(3 + i, 3 + (i - 1) % 3, i) for i in OLD]
ALLOC = PARAMS["allocation"]
ACTIVE = PARAMS["active"]
BOUNDS = {"union", "shadow"}
SHARED = {"common", "common_pair"}
MAIN = ("bridge", "pairs_fit", "pairs_bal", "paired")


def compact(value):
    return " ".join(value.casefold().split())


def source_keys(task, question):
    """Return normalized duplicate key and randomization key, using no answers."""
    if task in {"gqa", "mmlu"}:
        mapping = ast.parse(question.strip(), mode="eval").body
        assert isinstance(mapping, ast.Dict)

        def constant(name):
            (node,) = [
                node
                for key, node in zip(mapping.keys, mapping.values, strict=True)
                if isinstance(key, ast.Constant) and key.value == name
            ]
            assert isinstance(node, ast.Constant)
            return node.value

        text = compact(constant("question"))
        if task == "gqa":
            image = str(constant("image_id"))
            return (text, image), image
        return text, text
    text = compact(question)
    if task != "svamp":
        return text, text
    # Retain the entire problem when it has no separable final interrogative.
    clauses = re.split(r"(?<=[.?!])\s+", question.strip())
    if len(clauses) > 1 and re.fullmatch(r"[^.!?]*\?", clauses[-1]):
        clauses.pop()
    body = re.sub(r"\b[A-Z][a-z]+\b", "@", " ".join(clauses))
    return text, compact(re.sub(r"[0-9]+(?:[.,][0-9]+)*", "#", body))


def decode(task, raw, reference=False):
    field = compact(raw)
    if task == "mmlu":
        if reference:
            return "abcd"[int(field)]
        return field if field in tuple("abcd") else None
    if task in ("jigsaw", "strategyqa"):
        if reference:
            if task == "jigsaw":
                return Decimal(field) >= Decimal("0.5")
            return {"true": True, "false": False}[field]
        return {"yes": True, "no": False}.get(field)
    if task == "gqa":
        return field or None
    assert task in ("svamp", "gsm8k")
    if reference and task == "gsm8k":
        field = field.rsplit("####", 1)[1].strip()
    if not field.isascii() or "_" in field:
        return None
    if "," in field:
        integer = field.lstrip("+-").partition(".")[0]
        if not re.fullmatch(r"[0-9]{1,3}(,[0-9]{3})+", integer):
            return None
        if field.count(",") != integer.count(","):
            return None
    try:
        value = Decimal(field.replace(",", ""))
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def read_frame(task, roster, sensitivity):
    columns = ["prediction_" + r for r in ROSTERS[roster].split()]
    questions, groups = set(), defaultdict(list)
    with (SOURCE / (task + "_predictions.csv")).open(newline="") as stream:
        reader = csv.DictReader(stream)
        for column in columns + ["index", "question", "ground_truth"]:
            assert reader.fieldnames.count(column) == 1
        for index, record in enumerate(reader):
            assert int(record["index"]) == index
            question, group = source_keys(task, record["question"])
            questions.add(question)
            y = decode(task, record["ground_truth"], True)
            assert y is not None
            votes = tuple(decode(task, record[c]) for c in columns)
            groups[group].append((votes, y))
            if task == "jigsaw":
                toxicity = Decimal(record["ground_truth"])
                assert 0 <= toxicity <= 1
                for level, strict in (
                    ("0.4", False),
                    ("0.5", False),
                    ("0.5", True),
                    ("0.6", False),
                ):
                    threshold = Decimal(level)
                    label = toxicity > threshold if strict else toxicity >= threshold
                    total = sensitivity.setdefault(
                        (roster, level, str(strict)), Counter()
                    )
                    total["positive"] += label
                    total["old"] += loss(action(votes, OLD), label)
                    total["new"] += loss(action(votes, NEW), label)
    if task == "jigsaw":
        for k, total in sensitivity.items():
            if k[0] == roster:
                total["delta"] = total["new"] - total["old"]
                for field in total:
                    total[field] /= sum(map(len, groups.values()))
    return questions, list(groups.values())


def action(votes, panel):
    first = votes[panel[0]]
    return first if all(votes[i] == first for i in panel[1:]) else None


def panel_stats(rows, panel):
    outcomes = Counter()
    for votes, truth in rows:
        token = action(votes, panel)
        outcomes["invalid"] += any(votes[k] is None for k in panel)
        outcomes["review"] += token is None
        outcomes["release"] += token is not None
        outcomes["correct"] += token == truth
        outcomes["wrong"] += token is not None and token != truth
        outcomes["quick"] += (
            1
            + (votes[panel[0]] is not None)
            + (len(panel) == 3 and action(votes, panel[:2]) is not None)
        )
    return outcomes


def loss(token, truth):
    return int(token is not None and token != truth)


def pair_score(a, b, y, coeff, side):
    """Frozen cell order is old 5, new 5, cross 8 after valid agreement."""
    if a == b and a is not None:
        return int(a != y)
    if side != "cross":
        offset = 1 if side == "old" else 6
        if a is None and b is None:
            return coeff[offset + 4]
        invalid = a is None or b is None
        return coeff[offset + 2 * invalid + (a != y and b != y)]
    if a is None and b is None:
        return coeff[18]
    if a is None:
        return coeff[14 + (b != y)]
    if b is None:
        return coeff[16 + (a != y)]
    return coeff[11 if a == y else 12 if b == y else 13]


def triple_term(v, y, panel, coeff, denominator=9):
    if action(v, panel) is not None:
        return 0
    i, j, k = panel
    sign = 1 if i < 3 else -1

    def within(x, z):
        return pair_score(v[x], v[z], y, coeff, "old" if sign == 1 else "new")

    def between(x, z):
        old, new = sorted((x, z))
        return pair_score(v[old], v[new], y, coeff, "cross")

    if panel in ENDS:
        return sign * (within(i, j) + within(j, k) + within(k, i)) / 3
    return sign * ((between(i, k) + between(j, k)) / 2 - within(i, j)) / denominator


def link_terms(v, y, paths, weights):
    """Potential is single-voter error on a valid vote, zero on an invalid."""
    caught = [0, 0]
    differences = []
    for (i, j), weight in zip(paths, weights, strict=True):
        if action(v, OLD) is None:
            caught[0] += weight * loss(v[i], y)
        if action(v, NEW) is None:
            caught[1] -= weight * loss(v[j], y)
        if action(v, (i, j)) is None:
            differences.append(weight * (loss(v[j], y) - loss(v[i], y)))
        else:
            differences.append(0)
    return caught + differences


def cap_design(h):
    """Solve the frontier stationarity condition by bisection, or use the cap."""
    left, right = 0.0, h
    for _ in range(60):
        e = (left + right) / 2
        v = sqrt((h / 4 - e / 6) / (e / (1 - e) - 2 * e / 3 - e**2 / (9 * (1 - h))))
        t = e * v / (3 * (1 - h))
        c = 0.75 - v - t / 2
        a = (1 + 2 * c) / 3
        if 3 * v * a * (1 - 2 * e) > 2 * (1 - e) * (0.25 - v * v):
            left = e
        else:
            right = e
    p = a * (1 - e) / (v + a * (1 - e))
    return [p / 2] * 2 + [(1 - p) / 18] * 18, [1] + [c] * 10 + [0.5 + t] * 8


CAPS = {f"pairs_cap{h}": cap_design(h / 100) for h in (5, 20, 50)}
SERVICE = {
    "bridge": (ENDS + [LINK], [1 / 3] * 3),
    "common": ([OLD, HOLD], [0.5, 0.5]),
    "pairs_bal": (TRIPLES, [1 / 8] * 2 + [1 / 24] * 18),
    "lean": (REVERSE, [1 / 6] * 2 + [1 / 9] * 6),
    "eight": (CYCLIC, [1 / 8] * 8),
    "sparse8": (CYCLIC, [1 / 8] * 8),
    "forced": (ENDS + [t[:2] for t in CYCLIC[2:]], [1 / 8] * 8),
    **{k: (TRIPLES, p) for k, (p, _) in CAPS.items()},
    **{k: (ENDS + [LINK], ALLOC[k]) for k in ("bridge_votes", "bridge_sd")},
    **{k: (ENDS + CROSS, ALLOC[k]["p"]) for k in ("links", "links_avg")},
    **{k: (TRIPLES, ALLOC[k]["p"]) for k in ("pairs_sd", "pairs_fit")},
}
PURCHASE = {}
for method in ("scarce", "optimal"):
    cutoffs = sorted(set(ACTIVE[method] + [1]))
    PURCHASE[method] = [(high - low, high) for low, high in pairwise(cutoffs)]


def service_scores(v, y):
    scores = dict.fromkeys(
        ("bridge", "bridge_sd", "bridge_votes"), link_terms(v, y, [LINK], [1])
    )
    for method in ("links", "links_avg"):
        weights = ALLOC[method]["weights"]
        scores[method] = link_terms(v, y, CROSS, weights)
    for method in ("pairs_fit", "pairs_sd"):
        coeff = ALLOC[method]["weights"]
        scores[method] = [triple_term(v, y, t, coeff) for t in TRIPLES]
    for method, (_, coeff) in CAPS.items():
        scores[method] = [triple_term(v, y, t, coeff) for t in TRIPLES]
    scores["pairs_bal"] = scores["pairs_sd"]
    scores["common"] = [
        s * loss(v[1], y) if action(v, panel) is None else 0
        for s, panel in ((1, OLD), (-1, HOLD))
    ]
    scores["lean"] = [
        triple_term(v, y, t, [1] + [0] * 10 + [1 / 3] * 8, 3) for t in REVERSE
    ]
    # Eight-arm versions share endpoint terms up to the dense sign offsets.
    sparse = scores["pairs_sd"][:2]
    dense = [sparse[0] - 1 / 6, sparse[1] + 1 / 6]
    forced = sparse.copy()
    for t in CYCLIC[2:]:
        i, j, k = t
        scale = (1 if i < 3 else -1) / 3
        f = loss(action(v, (i, j)), y)
        forced.append(-scale * f)
        if action(v, t) is None:
            z = action(v, (i, k))
            sparse.append(scale * (loss(z, y) - f))
            dense.append(scale * ((z != y) - f - 0.5))
        else:
            sparse.append(0)
            dense.append(-scale / 2)
    scores.update(eight=dense, sparse8=sparse, forced=forced)
    return scores


def change_kind(a, b):
    if a == b:
        return 0
    return 1 if b is None else 2 if a is None else 3


def census(v, y, audits):
    """Check each identity before reduction, including the two set midpoints."""
    scores = service_scores(v, y)
    a, b, c = (action(v, panel) for panel in (OLD, NEW, HOLD))
    d, shared = (loss(x, y) - loss(a, y) for x in (b, c))
    category = change_kind(a, b)
    scores["paired"] = [d if category else 0]
    scores["paired_full"] = [d if (a is None or b is None or a != b) else 0]
    scores["common_pair"] = [shared if a != c else 0]
    scores["shadow"] = [d if x is None else 0 for x in (a, b)]
    scores["union"] = [sum(scores["shadow"])]
    scores["shadow_fix"] = [d / 2] * 2 if category == 3 else scores["shadow"]
    for mode, cuts in PURCHASE.items():
        p, m = ACTIVE[mode][category], ACTIVE["center"][category]
        scores[mode] = [
            width * (m + ((d - m) / p if p >= edge else 0)) for width, edge in cuts
        ]
    for mode, fraction in audits.items():
        terms = []
        for j, token in enumerate((a, b)):
            sign = 2 * j - 1
            pred = ACTIVE["release_risk"][j] if token is not None else 0
            adjustment = (1 - fraction) * pred if not mode.startswith("audit") else 0
            if fraction < 1:
                terms.append(sign * adjustment)
            terms.append(sign * (loss(token, y) - adjustment))
        scores[mode] = terms
    for method, terms in scores.items():
        expected = shared if method in SHARED else d
        if method in BOUNDS and category == 3:
            assert abs(d) <= 1 and fsum(terms) == 0
        else:
            assert abs(fsum(terms) - expected) < 5e-11, method
    return scores


def quotas(n, p):
    """Largest remainders, original position breaks ties, minimum two groups."""
    ideal = [n * x / fsum(p) for x in p]
    q = [max(2, int(i)) for i in ideal]
    while sum(q) != n:
        if sum(q) < n:
            q[max(range(len(q)), key=lambda i: ideal[i] - q[i])] += 1
        else:
            candidates = [j for j, x in enumerate(q) if x > 2]
            q[max(candidates, key=lambda i: q[i] - ideal[i])] -= 1
    assert sum(q) == n and min(q) >= 2
    return q


def exact(group_terms, group_sizes, counts):
    """Expanded centered cross products on *unscaled* group totals."""
    g = len(group_sizes)
    n = sum(group_sizes)
    row_totals = list(map(fsum, group_terms))
    delta = fsum(row_totals) / n

    def ss(x):
        return fsum(z * z for z in x) - fsum(x) ** 2 / g

    diagonals = zip(*group_terms, strict=True)
    term = fsum(ss(x) / m for x, m in zip(diagonals, counts, strict=True))
    factor = (g / n) ** 2 / (g - 1)
    var = factor * (term - ss(row_totals) / g)
    residual = [
        t - delta * size for t, size in zip(row_totals, group_sizes, strict=True)
    ]
    return sqrt(max(0, var)), sqrt(max(0, var + factor * ss(residual) / g))


def joint_stats(rows, second):
    tab = Counter()
    for votes, y in rows:
        a, b = action(votes, OLD), action(votes, second)
        kind = change_kind(a, b)
        d = loss(b, y) - loss(a, y)
        tab["both_defer"] += a is None and b is None
        tab["only_old"] += kind == 1
        tab["only_new"] += kind == 2
        tab["conflict"] += kind == 3
        tab["conflict_both_wrong"] += kind == 3 and not d
        tab["total_changed"] += kind != 0
        tab["delta"] += d
        tab["shadow_low"] += -1 if kind == 3 else d
        tab["shadow_high"] += 1 if kind == 3 else d
    for k in ("delta", "shadow_low", "shadow_high"):
        tab[k] /= len(rows)
    tab["incidence"] = tab["conflict"] / len(rows)
    return tab


def expense(calls, routine, extra=0, analytic=None, sequential=None, **other):
    """Counts if all inputs went to one arm, before fractional or integer routing."""
    return Counter(
        calls=calls,
        routine=routine,
        labels=routine + extra,
        extra=extra,
        analytic=routine if analytic is None else analytic,
        sequential=calls if sequential is None else sequential,
        price=calls / 100 + routine + extra,
        price_no_routine=calls / 100 + extra,
        **other,
    )


def resources(n, panels, full, shared_changes):
    rules = {}
    for method, (panels_used, proportions) in SERVICE.items():
        charges = []
        for j, t in enumerate(panels_used):
            p = panels[t]
            middle = j > 1
            force = middle and method == "forced"
            w = 0 if force else p["wrong"]
            h = p["review"]
            charges.append(
                expense(
                    len(t) * n,
                    h,
                    n - h if force else 0,
                    n if force else h,
                    intermediate=n * middle,
                    middle_reviews=n if force else middle * h,
                    middle_wrong=w * middle,
                    wrong=w,
                )
            )
        rules[method] = proportions, charges
    for mode in (
        "paired",
        "paired_full",
        "common_pair",
        "optimal",
        "scarce",
        "shadow",
        "shadow_fix",
        "union",
    ):
        shared = mode == "common_pair"
        t = shared_changes if shared else full
        counts = [t[k] for k in ("only_old", "only_new", "conflict")]
        one = counts[0] + counts[1]
        joint = one + t["both_defer"]
        conflict = counts[2]
        calls = (5 if shared else 6) * n
        sequential = calls if shared else sum(panels[t]["quick"] for t in ENDS)

        priced = partial(
            expense, calls, sequential=sequential, joint=joint, conflicts=conflict
        )

        if mode in PURCHASE:
            charges, probabilities = [], []
            for mass, high in PURCHASE[mode]:
                probabilities.append(mass)
                a, b, c = (
                    x if prob >= high else 0
                    for x, prob in zip(counts, ACTIVE[mode][1:], strict=True)
                )
                charges.append(priced(a + b, c, a + b + c))
        elif mode in ("shadow", "shadow_fix"):
            extra = conflict if mode == "shadow_fix" else 0
            probabilities = [0.5] * 2
            charges = [
                priced(x + t["both_defer"], extra, x + extra)
                for x in (counts[1], counts[0])
            ]
        else:
            extra = conflict if mode != "union" else 0
            h = joint if mode in ("union", "paired_full") else one
            probabilities = [1]
            charges = [priced(h, extra, one + extra)]
        rules[mode] = probabilities, charges
    audits = {f"audit{k}": k / 100 for k in (5, 10, 15, 100)}
    audits["adjust10"] = 0.10
    target = bill(*rules["pairs_fit"])["labels"]
    base = sum(panels[t]["review"] for t in ENDS) / 2
    if base < target < n:
        audits["equal_labels"] = (target - base) / (n - base)
    for mode, fraction in audits.items():
        probabilities, charges = [], []
        for t in ENDS:
            p = panels[t]
            if fraction < 1:
                probabilities.append((1 - fraction) / 2)
                charges.append(
                    expense(3 * n, p["review"], analytic=0, wrong=p["wrong"])
                )
            probabilities.append(fraction / 2)
            charges.append(
                expense(
                    3 * n, p["review"], p["release"], p["release"], wrong=p["wrong"]
                )
            )
        rules[mode] = probabilities, charges
    return rules, audits


def bill(p, charges, denominator=None):
    denom = fsum(p) if denominator is None else denominator
    return Counter(
        {
            k: fsum(x * cost[k] for x, cost in zip(p, charges, strict=True)) / denom
            for k in set().union(*charges)
        }
    )


def routes(n, g, rules, method):
    p, charges = rules[method]
    cost = bill(p, charges)
    pilot = bill(*rules["bridge"])
    limits = {"all": ("calls", float("inf")), "three": ("calls", 3 * n)}
    if method not in SHARED:
        limits.update(pilot=("calls", pilot["calls"]), price=("price", pilot["price"]))
    for budget, (measure, maximum) in limits.items():
        initial = int(min(g, g * maximum / cost[measure]) + 1e-10)
        for assigned in range(initial, 2 * len(p) - 1, -1):
            q = quotas(assigned, p)
            spent = bill(q, charges, g)
            if spent[measure] <= maximum + 1e-10 * n:
                yield budget, q, spent
                break


def diagnostics(n, panels, rules, estimates, traffic):
    for method, (_, p) in SERVICE.items():
        if method in ("forced", "common"):
            continue
        _, costs = rules[method]
        mixed = fsum(p[2:])
        active = bill(p, costs, n)
        middle = bill(p[2:], costs[2:], n * mixed)
        old_w = panels[OLD]["wrong"] / n
        new_w = panels[NEW]["wrong"] / n
        # The locked proportions are rounded to twelve decimal places.
        old_share = p[0] + mixed / 2
        ref_w = old_share * old_w + (1 - old_share) * new_w
        ref_h = (
            old_share * panels[OLD]["review"] + (1 - old_share) * panels[NEW]["review"]
        ) / n
        excess = active["wrong"] - ref_w
        excess_h = active["routine"] - ref_h
        traffic[method] = {
            "assigned_mix": mixed,
            "wrong": active["wrong"],
            "review": active["routine"],
            "release": 1 - active["routine"],
            "mixed_wrong": middle["wrong"],
            "mixed_review": middle["routine"],
            "replaces_old_delta": active["wrong"] - old_w,
            "replaces_new_delta": active["wrong"] - new_w,
            "vs_matched_endpoints": excess,
            "review_delta": excess_h,
            "loss_vs_endpoints": 100 * excess + excess_h + (active["calls"] - 3) / 100,
        }
        estimates[method + "_wrong"] = active["wrong"]
        estimates[method + "_review"] = active["routine"]
        estimates[method + "_mix_delta"] = middle["wrong"] - (old_w + new_w) / 2
        estimates[method + "_excess"] = excess
        estimates[method + "_excess_reviews"] = excess_h


def audit(task, roster, groups, questions, tables):
    key = task, roster
    rows = [item for group in groups for item in group]
    sizes = list(map(len, groups))
    n, g = len(rows), len(groups)
    tables["population"][task,] = {
        "items": n,
        "groups": g,
        "unique_questions": len(questions),
        "max_group": max(sizes),
    }
    all_panels = {t for panels, _ in SERVICE.values() for t in panels}
    panels = {t: panel_stats(rows, t) for t in all_panels}
    for t in TRIPLES + CROSS + [HOLD]:
        p = panels[t]
        card = {k: p[k] for k in ("invalid", "review", "release", "correct", "wrong")}
        card.update(
            n=n,
            g=g,
            wrong_per_input=p["wrong"] / n,
            wrong_given_release=p["wrong"] / p["release"],
        )
        tables["panels"][*key, "".join(map(str, t))] = card
    full, partial = (joint_stats(rows, t) for t in (NEW, HOLD))
    tables["identified"][key] = full
    point = {"delta": full["delta"], "partial_delta": partial["delta"]}
    for prefix, panel in zip(("old", "partial", "new"), (OLD, HOLD, NEW), strict=True):
        p = panels[panel]
        for metric in ("correct", "release", "wrong"):
            point[prefix + "_" + metric] = p[metric] / n
        point[prefix + "_given_release"] = p["wrong"] / p["release"]
    point["coverage_delta"] = point["new_release"] - point["old_release"]
    point["conditional_delta"] = point["new_given_release"] - point["old_given_release"]
    point["reference_midpoint"] = (point["old_wrong"] + point["new_wrong"]) / 2
    rules, audits = resources(n, panels, full, partial)
    traffic = {}
    diagnostics(n, panels, rules, point, traffic)
    for name, values in traffic.items():
        tables["traffic"][*key, name] = values
    for name, value in point.items():
        tables["estimates"][*key, name] = {"estimate": value}

    data = defaultdict(list)
    for group in groups:
        group_scores = [census(*item, audits) for item in group]
        assert set(group_scores[0]) == set(rules)
        for method in group_scores[0]:
            terms = [row[method] for row in group_scores]
            data[method].append([fsum(c) for c in zip(*terms, strict=True)])
    sd = {}
    for method, scores in data.items():
        target = partial if method in SHARED else full
        delta = target["delta"]
        for budget, q, spent in routes(n, g, rules, method):
            key_mode = (*key, method, budget)
            exact_sd, fresh = exact(scores, sizes, q)
            if budget == "three":
                sd[method] = exact_sd
            base = {
                "bank_n": n,
                "bank_groups": g,
                "assigned_groups": sum(q),
                "expected_inputs": n * sum(q) / g,
                "allocation": "|".join(map(str, q)),
            }
            risk = dict(**base, delta=delta, exact_sd=exact_sd)
            if method in BOUNDS:
                risk.update(
                    ident_low=full["shadow_low"], ident_high=full["shadow_high"]
                )
            else:
                risk.update(ident_low=delta, ident_high=delta, fresh_se=fresh)
            tables["assignment"][key_mode] = risk
            for field in (
                "intermediate",
                "middle_reviews",
                "middle_wrong",
                "joint",
                "conflicts",
            ):
                spent.setdefault(field, 0)
            tables["resources"][key_mode] = {**base, **spent}
    print(
        roster,
        task,
        n,
        g,
        max(sizes),
        *(panels[t]["wrong"] for t in (*ENDS, LINK)),
        *(round(1000 * sd[m], 6) for m in MAIN),
    )
    return panels


KEYS = {
    "population": ("task",),
    "jigsaw": ("roster", "threshold", "strict"),
    "panels": ("task", "roster", "roles"),
    "identified": ("task", "roster"),
    "traffic": ("task", "roster", "design"),
    "estimates": ("task", "roster", "metric"),
    "assignment": ("task", "roster", "design", "budget"),
    "resources": ("task", "roster", "design", "budget"),
}


def compare(tables):
    """Read aggregate comparands only after all independent computations."""
    failed = []
    for name, keys in KEYS.items():
        seen = set()
        checked = 0
        with (BASE / "results" / (name + ".csv")).open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("task", "jigsaw") not in (*PILOTS, *FRESH, "jigsaw"):
                    continue
                if row.get("design") == "abstain":
                    continue
                k = tuple(row[x] for x in keys)
                assert k not in seen and k in tables[name], (name, k)
                seen.add(k)
                for field, value in tables[name][k].items():
                    other = row[field]
                    same = (
                        value == other
                        if isinstance(value, str)
                        else other
                        and isclose(float(other), value, rel_tol=1e-12, abs_tol=1e-10)
                    )
                    if not same:
                        failed.append((name, k, field, value, other))
                    checked += 1
        assert seen == tables[name].keys(), (name, tables[name].keys() - seen)
        print(f"{name} checked {len(seen)} rows and {checked} fields")
    if failed:
        print("Discrepancies", Counter((a, c) for a, _, c, _, _ in failed))
        for failure in failed[:12]:
            print(failure)
        raise AssertionError(f"{len(failed)} differences")


def main():
    computed, tables, keys = {}, defaultdict(dict), set()
    print(
        "roster task inputs groups max wrong(old new link) SD/1000(bridge fit bal paired)"
    )
    for roster in ROSTERS:
        tasks = PILOTS if roster == "development" else (*FRESH, "jigsaw")
        for task in tasks:
            questions, groups = read_frame(task, roster, tables["jigsaw"])
            if roster != "composition":
                texts = {x[0] if isinstance(x, tuple) else x for x in questions}
                assert keys.isdisjoint(texts)
                keys.update(texts)
            computed[task, roster] = audit(task, roster, groups, questions, tables)
    for m in ("link", "pair"):
        ids = ENDS + CROSS if m == "link" else TRIPLES
        for t, price in zip(ids, ALLOC["prices"][m], strict=True):
            p = 0.01 * len(t)
            for task in PILOTS:
                stats = computed[task, "development"][t]
                p += stats["review"] / (stats["review"] + stats["release"]) / 2
            assert isclose(p, price, abs_tol=1e-11)
    for method in MAIN:
        s = [
            tables["assignment"][t, "turnover", method, "three"]["exact_sd"]
            for t in FRESH
        ]
        print(
            method,
            "mean SD and combined SD per 1000",
            round(1000 * fsum(s) / 3, 6),
            round(1000 * sqrt(fsum(x * x for x in s)) / 3, 6),
        )
    compare(tables)


if __name__ == "__main__":
    main()
