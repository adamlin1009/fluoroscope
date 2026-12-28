"""Independent PA1 audit of fixed-law extrema, shared completions and reference flips.

Python 3.12 standard library only. The sole private input is the SHA-checked
X1 decisions file. No private data are emitted. By default no PA1 results are
read. --check DIR compares previously computed exact answers with aggregate CSVs.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
from hashlib import file_digest
from itertools import combinations, product
from math import gcd, lcm, log2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASKS = ("tabfact", "boolq", "semtab", "scitail", "ruletaker")
WRITERS = ("qwen", "olmo")
TRIPLES = tuple(product(range(3), repeat=3))
STARTS = tuple(combinations(range(6), 3))
FIELDS = ("correct", "wrong", "defer", "coverage", "unsafe")
# The zero residue is A. The singleton minus the repeat determines the other residues.
A, PLUS, MINUS = (tuple(2 * (sum(t) % 3 == k) for t in TRIPLES) for k in range(3))
B = tuple(1 - a // 2 for a in A)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def vertices():
    """Enumerate the 3×3×3 pair-uniform polytope by exact half-space clipping.

    Scale by nine so each axis line sums to one. The first 2×2×2 subarray
    determines the other 19 entries. Start at the vertices of [0,1]^8 and
    impose nonnegativity on these 19 entries successively. A vertex is encoded
    as (denominator, 27 numerators). Track the tight inequalities as a bitset.
    Return probabilities as integer numerators over 18 in TRIPLES order.
    """
    free = tuple(product(range(2), repeat=3))
    order = sorted((t for t in TRIPLES if 2 in t), key=lambda t: t.count(2))
    poly = {}
    for bits in product((0, 1), repeat=8):
        q = dict(zip(free, bits, strict=True))
        for t in order:
            j = t.index(2)
            q[t] = 1 - sum(q[t[:j] + (i,) + t[j + 1 :]] for i in range(2))
        poly[(1, *(q[t] for t in TRIPLES))] = sum(1 << (2 * i + b) for i, b in enumerate(bits))

    for k, t in enumerate(order, 16):
        j = 1 + TRIPLES.index(t)
        keep = {v: a | ((1 << k) if v[j] == 0 else 0) for v, a in poly.items() if v[j] >= 0}
        for u, a in poly.items():
            if u[j] >= 0:
                continue
            for v, b in poly.items():
                common = a & b
                if v[j] <= 0 or common.bit_count() < 7:
                    continue
                # Two vertices are adjacent iff no third vertex lies on every
                # common tight hyperplane. Those hyperplanes cut out their
                # smallest common face. Any edge has codimension seven here.
                if any(c & common == common and c != a and c != b for c in poly.values()):
                    continue
                w = tuple(v[j] * x - u[j] * y for x, y in zip(u, v, strict=True))
                d = gcd(*w)
                keep[tuple(x // d for x in w)] = common | (1 << k)
        poly = keep

    laws = []
    for den, *num in poly:
        check(den in (1, 2), "Unexpected vertex denominator")
        law = tuple(2 * a // den for a in num)
        check(min(law) >= 0 and sum(law) == 18, "Invalid vertex")
        for i, j in combinations(range(3), 2):
            pairs = Counter()
            for t, m in zip(TRIPLES, law, strict=True):
                pairs[t[i], t[j]] += m
            check(len(pairs) == 9 and set(pairs.values()) == {2}, "Pair mismatch")
        laws.append(law)
    check(len(set(laws)) == len(laws), "Duplicate vertex")
    check({A, PLUS, MINUS} <= set(laws), "Missing integral vertex")
    return sorted(laws)


def records():
    expected = json.loads((ROOT / "studies/review_or_resample/results/manifest.json").read_text())
    path = ROOT / "artifacts/reviewer/expansion/private/joined/decisions.jsonl"
    with path.open("rb") as f:
        check(
            file_digest(f, "sha256").hexdigest() == expected["join"]["files"]["decisions"],
            "Decisions file digest mismatch",
        )
        f.seek(0)
        for line in f:
            r = json.loads(line)
            if r["corpus"] == "stints":
                continue
            check(r["corpus"] in TASKS and r["writer"] in WRITERS, "Unexpected population")
            check(len(r["drafts"]) == 6 and len(r["reads"]) == 3, "Bank dimensions")
            check(all(len(row) == 6 for row in r["reads"]), "Reader dimensions")
            check(r["label"] in (0, 1), "Missing reference")
            yield r


@cache
def events(grid):
    """Use -1 for failed votes and enumerate actual issued decisions."""
    answers = []
    for a, b, c in TRIPLES:
        votes = grid[a], grid[3 + b], grid[6 + c]
        if -1 in votes:
            answers.append((0, 0, 1, 0, 0))
        else:
            right = sum(votes)
            answers.append((right >= 2, right < 2, 0, right in (0, 3), right == 0))
    return tuple(zip(*answers, strict=True))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


AB = tuple(a - b for a, b in zip(A, B, strict=True))
CYCLES = tuple(a - b for a, b in zip(PLUS, MINUS, strict=True))


@cache
def signed(grid):
    return tuple(dot(AB, e) for e in events(grid))


@cache
def binary(grid):
    """Return both signed W differences and common unanimity, in eighteenths."""
    c, _, f, u, w = events(grid)
    check(not any(f), "Incomplete fill")
    coverage = {dot(law, u) for law in (A, B, PLUS, MINUS)}
    check(len(coverage) == 1, "Unequal binary coverage")
    for weights in (AB, CYCLES):
        check(2 * dot(weights, w) == dot(weights, c), "Failure of binary identity")
    return dot(AB, w), dot(CYCLES, w), coverage.pop()


def sum_columns(rows, n):
    return tuple(map(sum, zip((0,) * n, *rows, strict=True)))


def fill_bank(reads, holes):
    """Complete the entire 18-cell array first, then take all affected triples."""
    free = sorted({j for grid in holes for j in grid if reads[j] == -1})
    options = []
    for fill in product((0, 1), repeat=len(free)):
        whole = list(reads)
        for j, bit in zip(free, fill, strict=True):
            whole[j] = bit
        options.append([binary(tuple(whole[j] for j in grid)) for grid in holes])
    natural = sum_columns((signed(tuple(reads[j] for j in grid)) for grid in holes), 5)
    check(sum(v[0] for v in options[-1]) == natural[4], "All-correct fill changed W")
    joint = set(sum_columns(world, 3) for world in options)
    # If each start is free to choose its own world, both contrasts can only widen.
    loose = []
    for j in range(2):
        for op in (min, max):
            val = sum(op(v[j] for v in column) for column in zip(*options, strict=True))
            loose.append(val)
    return joint, loose, len(free)


@dataclass
class Stratum:
    by_input: dict = field(default_factory=dict)
    changes: dict = field(default_factory=dict)
    all_grids: Counter = field(default_factory=Counter)
    complete: Counter = field(default_factory=Counter)
    stops: int = 0
    fills: list = field(default_factory=list)

    def count(self, r):
        drafts = r["drafts"]
        reads = tuple(-1 if v is None else int(v == r["label"]) for row in r["reads"] for v in row)
        holes, deltas, changes = [], [], []
        for start in STARTS:
            votes = {drafts[i] for i in start}
            if None in votes:
                continue
            if len(votes) == 1:
                self.stops += 1
                continue
            idx = tuple(i + row for row in (0, 6, 12) for i in start)
            grid = tuple(reads[j] for j in idx)
            self.all_grids[grid] += 1
            deltas.append(signed(grid))
            _, _, _, u, w = events(grid)
            changes.append(tuple(x - 2 * y for x, y in zip(u, w, strict=True)))
            if -1 in grid:
                holes.append(idx)
            else:
                self.complete[grid] += 1
        if holes:
            self.fills.append(fill_bank(reads, holes))
        check(r["id"] not in self.by_input, "Duplicate record")
        self.by_input[r["id"]] = sum_columns(deltas, 5)
        if changes:
            self.changes[r["id"]] = sum_columns(changes, 27)


def collect():
    strata = {(t, w): Stratum() for t, w in product(TASKS, WRITERS)}
    for r in records():
        strata[r["corpus"], r["writer"]].count(r)
    for t in TASKS:
        check(
            strata[t, "qwen"].by_input.keys() == strata[t, "olmo"].by_input.keys(),
            "Unpaired writers",
        )
    check(sum(len(s.by_input) for s in strata.values()) == 2 * 7647, "Roster size")
    return strata


def weighted(strata, tasks, writers):
    parts = [strata[t, w] for t, w in product(tasks, writers)]
    scale = lcm(*(len(p.by_input) for p in parts))
    return [(scale // len(p.by_input), p) for p in parts]


def schedule(parts, laws, stage):
    grids = Counter()
    for wt, part in parts:
        for g, n in (part.complete if stage == "complete" else part.all_grids).items():
            grids[g] += wt * n
    den = 18 * grids.total()
    for j, fieldname in enumerate(FIELDS):
        scores = sum_columns((tuple(n * z for z in events(g)[j]) for g, n in grids.items()), 27)
        values = [dot(q, scores) for q in laws]
        lo, hi = min(values), max(values)
        a, b, plus, minus = (dot(q, scores) for q in (A, B, PLUS, MINUS))
        quantities = dict(
            A=a,
            B=b,
            later=plus,
            earlier=minus,
            minimum=lo,
            maximum=hi,
            width=hi - lo,
            anonymous_width=abs(a - b),
            two_slot_width=abs(plus - minus),
        )
        extrema = [[q for q, x in zip(laws, values, strict=True) if x == z] for z in (lo, hi)]
        yield fieldname, {k: Fraction(v, den) for k, v in quantities.items()}, extrema


def ratio(base, options, j, op):
    """Dinkelbach search with exact integer residuals and a finite candidate set."""
    if base[2] + sum(min(v[2] for v in group) for group in options) == 0:
        return None
    x, y = 0, 1
    while True:
        chosen = [op(group, key=lambda v: y * v[j] - x * v[2]) for group in options]
        num = base[j] + sum(v[j] for v in chosen)
        den = base[2] + sum(v[2] for v in chosen)
        if num * y == den * x:
            return Fraction(num, den)
        x, y = num, den


def completions(parts):
    screen = sum(wt * 20 * len(p.by_input) for wt, p in parts)
    stops = sum(wt * p.stops for wt, p in parts)
    split = sum(wt * p.all_grids.total() for wt, p in parts)
    missed = split - sum(wt * p.complete.total() for wt, p in parts)
    fixed = sum_columns(
        (tuple(wt * n * z for z in binary(g)) for wt, p in parts for g, n in p.complete.items()), 3
    )
    options = [
        [tuple(wt * z for z in v) for v in group] for wt, p in parts for group, _, _ in p.fills
    ]
    loose = sum_columns((tuple(wt * z for z in q) for wt, p in parts for _, q, _ in p.fills), 4)
    stages = {"split": split, "incomplete": missed, "screened": screen, "service": screen}
    for stage, mass in stages.items():
        base = list(fixed) if stage != "incomplete" else [0, 0, 0]
        if stage == "service":
            base[2] += 18 * stops
        for j, law in enumerate(("A_minus_B", "later_minus_earlier")):
            bounds = [sum(op(v[j] for v in group) for group in options) for op in (min, max)]
            check(
                loose[2 * j] <= bounds[0] <= bounds[1] <= loose[2 * j + 1], "Widened by consistency"
            )
            low, high = (ratio(base, options, j, op) for op in (min, max))
            den = Fraction(mass, screen)
            yield (
                stage,
                law,
                "risk",
                dict(denominator=den, minimum=low, maximum=high, outer_low=None, outer_high=None),
            )
            for name, scale in (
                ("unsafe", 1),
                ("matched_unsafe", 1),
                ("correct", 2),
                ("wrong", -2),
                ("coverage", 0),
                ("issued", 0),
                ("defer", 0),
            ):
                ends = [None] * 4
                if mass:
                    ends = [
                        Fraction((base[j] + z) * scale, 18 * mass)
                        for z in (*bounds, *loose[2 * j : 2 * j + 2])
                    ]
                    ends = sorted(ends[:2]) + sorted(ends[2:])
                yield (
                    stage,
                    law,
                    name,
                    dict(
                        denominator=den,
                        minimum=ends[0],
                        maximum=ends[1],
                        outer_low=ends[2],
                        outer_high=ends[3],
                    ),
                )


def stressed(parts):
    """Reverse each reference across both writers, unknown additional links excluded."""
    den = sum(18 * wt * p.all_grids.total() for wt, p in parts)
    for j, name in ((4, "unsafe"), (0, "correct")):
        shift = defaultdict(int)
        total = 0
        for wt, p in parts:
            for key, v in p.by_input.items():
                total += wt * v[j]
                shift[key] += wt * (v[3] - 2 * v[4] if j == 4 else v[1] - v[0])
        low = [total]
        high = [total]
        for d in sorted(shift.values()):
            low.append(low[-1] + min(0, d))
        for d in sorted(shift.values(), reverse=True):
            high.append(high[-1] + max(0, d))
        first = next(
            (i for i, (lo, hi) in enumerate(zip(low, high, strict=True)) if lo <= 0 <= hi), None
        )
        neg = next((i for i, z in enumerate(low) if 1000 * z <= -den), None)
        pos = next((i for i, z in enumerate(high) if 1000 * z >= den), None)
        for k in {0, 1, 5, 10, (len(shift) + 99) // 100, len(shift)}:
            yield (
                name,
                str(k),
                dict(
                    minimum=Fraction(low[k], den),
                    maximum=Fraction(high[k], den),
                    first_zero=first,
                    first_negative_1_per_1000=neg,
                    first_positive_1_per_1000=pos,
                ),
            )


def width_stress(parts, laws):
    """Largest common-law W width attainable under an adversarial label budget."""
    den = sum(18 * wt * p.all_grids.total() for wt, p in parts)
    base = sum_columns(
        (
            tuple(wt * n * a for a in events(g)[4])
            for wt, p in parts
            for g, n in p.all_grids.items()
        ),
        27,
    )
    values = [dot(q, base) for q in laws]
    changes = defaultdict(list)
    for wt, part in parts:
        for key, row in part.changes.items():
            changes[key].append(tuple(wt * x for x in row))
    effects = []
    for rows in changes.values():
        delta = sum_columns(rows, 27)
        shift = [dot(q, delta) for q in laws]
        if max(shift) > min(shift):
            effects.append(shift)
    best = [0] * 11
    for i, j in product(range(len(laws)), repeat=2):
        # Max over reference sets, then laws, equals max over laws, then sets.
        gains = sorted((row[i] - row[j] for row in effects if row[i] > row[j]), reverse=True)
        total = values[i] - values[j]
        for k in range(len(best)):
            best[k] = max(best[k], total)
            if k < len(gains):
                total += gains[k]
    return [Fraction(x, den) for x in best]


def unresolved(parts):
    """Greedy priority is sharp because every unresolved reference contributes one width."""
    den = sum(18 * wt * p.all_grids.total() for wt, p in parts)
    shifts = defaultdict(int)
    for wt, part in parts:
        for key, v in part.by_input.items():
            shifts[key] += wt * (v[3] - 2 * v[4])
    widths = sorted(map(abs, shifts.values()))
    remaining = sum(widths)
    n = len(widths)
    out = {}
    for target in ("", "0.01", "0.005", "0.002", "0.001", "0.0005", "0.0001", "0.0"):
        while target and remaining > Fraction(target) * den:
            remaining -= widths.pop()
        k = n - len(widths)
        out[target,] = dict(
            resolved=k, total=n, remaining_width=Fraction(remaining, den), fraction=Fraction(k, n)
        )
    return out


def calculate():
    laws = vertices()
    types = Counter((q.count(2), q.count(1)) for q in laws)
    check(types == {(9, 0): 12, (1, 16): 54}, "Unexpected vertex profiles")
    strata = collect()
    census = {
        key: dict(
            affected_banks=len(p.fills),
            incomplete=p.all_grids.total() - p.complete.total(),
            max_free_cells=max((n for _, _, n in p.fills), default=0),
            local_worlds_visited=sum(2**n for _, _, n in p.fills),
        )
        for key, p in strata.items()
    }
    print(f"{len(laws)} vertices, by (1/9 cells, 1/18 cells) {dict(types)}")
    print(
        "Affected banks, incomplete starts, local fills",
        *(
            sum(v[k] for v in census.values())
            for k in ("affected_banks", "incomplete", "local_worlds_visited")
        ),
    )
    schedules, limits, labels = {}, {}, {}
    scopes = {
        "all": TASKS,
        **{t: (t,) for t in TASKS},
        **{"without_" + t: tuple(x for x in TASKS if x != t) for t in TASKS},
    }
    writers = {"both": WRITERS, **{w: (w,) for w in WRITERS}}
    for (scope, tasks), (writer, group) in product(scopes.items(), writers.items()):
        if scope.startswith("without_") and writer != "both":
            continue
        parts = weighted(strata, tasks, group)
        for stage, law, metric, row in completions(parts):
            limits[scope, writer, stage, law, metric] = row
        if scope.startswith("without_"):
            continue
        for metric, k, row in stressed(parts):
            labels[scope, writer, metric, k] = row
        if scope != "all" and writer != "both":
            continue
        for stage in ("split", "complete"):
            for metric, row, extremes in schedule(parts, laws, stage):
                schedules[scope, writer, stage, metric] = row
                if (scope, writer, metric) == ("all", "both", "unsafe"):
                    print(stage, "exact common-law W width", row["width"])
                    print("Per 1,000", {k: round(1000 * float(v), 9) for k, v in row.items()})
                    for tag, opts in zip(("minimum", "maximum"), extremes, strict=True):
                        check(len(opts) == 1, "Nonunique W optimum")
                        law = opts[0]
                        h = -sum(p / 18 * log2(p / 18) for p in law if p)
                        print(
                            tag,
                            "bits",
                            round(h, 9),
                            "support",
                            [a for a, v in zip(TRIPLES, law, strict=True) if v],
                        )
    r = limits["all", "both", "split", "A_minus_B", "unsafe"]
    print(
        "Completion range per 1,000",
        {k: round(float(v) * 1000, 9) for k, v in r.items() if k != "denominator"},
    )
    print("Reference sensitivity", labels["all", "both", "unsafe", "0"])
    full = weighted(strata, TASKS, WRITERS)
    tail = width_stress(full, laws)
    check(tail[0] == schedules["all", "both", "split", "unsafe"]["width"], "Baseline LP mismatch")
    print(
        "Largest W width per 1,000 with 0–10 reference reversals",
        [round(1000 * float(v), 9) for v in tail],
    )
    summary = {(): dict(n_vertices=len(laws), n_latin=types[9, 0], width=tail[0])}
    return census, limits, labels, schedules, unresolved(full), summary


def compare(directory, tables):
    # Only open PA1 estimates once all exact computations are complete.
    fields = ("scope", "writer")
    specs = [
        ("fill_census", ("task", "writer")),
        ("completions", (*fields, "stage", "comparison", "metric")),
        ("label_stress", (*fields, "metric", "budget")),
        ("schedule", (*fields, "stage", "metric")),
        ("annotation", ("target_width",)),
        ("width_sensitivity", ()),
    ]
    maximum = 0
    count = 0
    for expected, (name, keys) in zip(tables, specs, strict=True):
        seen = set()
        path = directory / f"{name}.csv"
        if name in {"annotation", "width_sensitivity"} and not path.exists():
            continue
        with path.open() as f:
            for row in csv.DictReader(f):
                if name == "label_stress" and row["unit"] != "reference":
                    continue
                key = tuple(row[k] for k in keys)
                check(
                    key not in seen and key in expected,
                    f"Unexpected or duplicated {name} row {key}",
                )
                seen.add(key)
                for fieldname, value in expected[key].items():
                    observed = row[fieldname]
                    where = f"{name} {key} {fieldname}"
                    if value is None:
                        check(observed == "", f"Expected undefined {where}")
                    else:
                        error = abs(float(observed) - float(value))
                        check(error <= 1e-12, f"Numeric mismatch {where}")
                        maximum = max(maximum, error)
                    count += 1
        check(seen == set(expected), f"Missing {name} rows")
        print(name, len(seen), "rows matched")
    print(f"Checked {count} fields, maximum difference {maximum:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="PA1 aggregate CSV directory")
    args = parser.parse_args()
    tables = calculate()
    if args.check:
        compare(args.check, tables)
