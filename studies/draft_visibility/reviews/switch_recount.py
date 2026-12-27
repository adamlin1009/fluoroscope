"""Independent DV1c point audit. Print only pooled statistics from the sealed archive."""

from collections import Counter
from itertools import permutations, product
import json
from math import comb

from studies.draft_visibility.archive import coded, load

# All signed comparisons run from a wrong draft to a correct draft. Reversing
# the reference reverses both the endpoints and their binary outcome coding.
WRONG, RIGHT, MISSING = range(3)


def decide(a, b, c):
    if MISSING in (a, b, c):
        return MISSING
    return sorted((a, b, c))[1]


def signed(before, after):
    return 0 if MISSING in (before, after) else after - before


def check_symmetry():
    """Exhaust the four relevant reader outputs, including missing votes."""
    flip = {WRONG: RIGHT, RIGHT: WRONG, MISSING: MISSING}
    for a, b, r, s in product(range(3), repeat=4):
        delta = signed(decide(a, b, r), decide(a, b, s))
        swapped = signed(decide(flip[a], flip[b], flip[s]), decide(flip[a], flip[b], flip[r]))
        assert delta == swapped == ({a, b} == {WRONG, RIGHT}) * signed(r, s)


def enumerate_pairs(slots, reads, blind, splits):
    """Count each ordered assignment on this writer and question exactly once."""
    tally = Counter()
    control = decide(*blind)
    for focus, first, second in permutations(range(3)):
        # Fix reader first to a wrong draft, second to a right one.
        # Permuting the readers includes the other orientation.
        for low, high in product(*slots):
            a, b = reads[first][low], reads[second][high]
            pivotal = {a, b} == {WRONG, RIGHT}
            choices = [[s for s in side if s not in (low, high)] for side in slots]
            for x, y in product(*choices):
                r, s = reads[focus][x], reads[focus][y]
                p, q = decide(a, b, r), decide(a, b, s)
                delta = signed(p, q)
                assert delta == pivotal * signed(r, s)
                tally["pairs"] += 1
                tally["pivotal"] += pivotal
                tally["follow"] += delta == 1
                tally["oppose"] += delta == -1
                tally["one_sided"] += (p == MISSING) != (q == MISSING)
                tally["right_only_correct"] += p == MISSING and q == RIGHT
                tally["right_only_wrong"] += p == MISSING and q == WRONG
                tally["wrong_only_correct"] += q == MISSING and p == RIGHT
                tally["wrong_only_wrong"] += q == MISSING and p == WRONG
                tally["both_defer"] += p == q == MISSING
                tally["focal_follow"] += signed(r, s) == 1
                tally["focal_oppose"] += signed(r, s) == -1
                tally["focal_one_sided"] += (r == MISSING) != (s == MISSING)
                tally[f"C{control}"] += 1
                tally[f"D_wrong{p}"] += 1
                tally[f"D_right{q}"] += 1
            if tuple(map(len, choices)) == (2, 2):
                # Two orders on each side, matching the four cross-side pairs.
                for side in choices:
                    for x, y in permutations(side):
                        p = decide(a, b, reads[focus][x])
                        q = decide(a, b, reads[focus][y])
                        tally["same_pairs"] += 1
                        tally["same_reverse"] += abs(signed(p, q))
                        tally["same_change"] += p != q
    count = tally["pairs"]
    assert count == 6 * len(slots[0]) * len(slots[1]) * (len(slots[0]) - 1) * (len(slots[1]) - 1)
    assert tally["D_right1"] - tally["D_wrong1"] == (
        tally["follow"]
        - tally["oppose"]
        + tally["right_only_correct"]
        - tally["wrong_only_correct"]
    )
    # Independently count the marginals by going over ordered three-slot starts.
    by_start = [Counter(), Counter()]
    for x, y, z in permutations(slots[0] + slots[1], 3):
        votes = sum(i in slots[1] for i in (x, y, z))
        if votes in (1, 2):
            by_start[votes - 1][decide(reads[0][x], reads[1][y], reads[2][z])] += 1
    assert sum(c.total() for c in by_start) == 6 * splits
    for side, c in zip(("wrong", "right"), by_start, strict=True):
        for state in range(3):
            assert c[state] * count == tally[f"D_{side}{state}"] * c.total()
    return tally


def normalize(counts):
    """Counts may carry source weights. Divide only after pooling."""
    mass = counts["pairs"]
    out = {key: value / mass for key, value in counts.items() if key != "pairs"}
    for arm in ("C", "D_right", "D_wrong"):
        out.setdefault(f"{arm}2", 0)
    out["signed"] = out["follow"] - out["oppose"]
    out["focal_signed"] = out["focal_follow"] - out["focal_oppose"]
    out["reverse"] = out["follow"] + out["oppose"]
    out["change"] = out["reverse"] + out["one_sided"]
    for side in ("wrong", "right"):
        out[side] = out[f"D_{side}1"] - out["C1"]
    out["difference"] = out["right"] - out["wrong"]
    out["balanced"] = (out["right"] + out["wrong"]) / 2
    return {k: round(v, 12) for k, v in out.items()}


def audit(archive, recovery):
    raw, weighted, uniform, placebo, support = (Counter() for _ in range(5))
    represented = set()
    total_mass = 0.0
    for task in archive.tables.values():
        n = len(task.group_index)
        for bank in task.writers.values():
            drafts, reads, blind = coded(bank, recovered=recovery)
            for i, row in enumerate(drafts.tolist()):
                slots = [[j for j in range(6) if row[j] == v] for v in (WRONG, RIGHT)]
                a, b = map(len, slots)
                splits = comb(a, 2) * b + comb(b, 2) * a
                support["all_splits"] += splits
                total_mass += splits / n
                if min(a, b) < 2:
                    continue
                represented.add((task.title, i))
                support["eligible_banks"] += 1
                support["eligible_splits"] += splits
                support["incomplete_eligible_banks"] += a + b < 6
                counts = enumerate_pairs(slots, reads[i].tolist(), blind[i].tolist(), splits)
                raw.update(counts)
                rates = {key: value / counts["pairs"] / n for key, value in counts.items()}
                uniform.update(rates)
                weighted.update({key: value * splits for key, value in rates.items()})
                if a == b == 3:
                    assert counts["same_pairs"] == counts["pairs"]
                    support["placebo_banks"] += 1
                    placebo.update(rates)
    support["eligible_questions"] = len(represented)
    support["share"] = round(weighted["pairs"] / total_mass, 12)
    support["split_probability"] = round(total_mass / (5 * 2 * 20), 12)
    support["eligible_probability"] = round(weighted["pairs"] / (5 * 2 * 20), 12)
    for counts in (weighted, uniform):
        for key in ("same_pairs", "same_reverse", "same_change"):
            counts.pop(key)
    cross = normalize(placebo)
    return {
        "support": dict(support),
        "raw_counts": dict(raw),
        "split_weighted": normalize(weighted),
        "uniform": normalize(uniform),
        "placebo": {k: cross[k] for k in ("reverse", "same_reverse", "change", "same_change")},
    }


if __name__ == "__main__":
    check_symmetry()
    source = load()
    for recovered in (False, True):
        print("forced" if recovered else "natural")
        print(json.dumps(audit(source, recovered), sort_keys=True, indent=2))
