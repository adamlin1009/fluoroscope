"""Recount the two sealed cohorts using only joined verdicts and Python's standard library.

Run from the repository root. The joined inputs are private. Only aggregate statistics
are printed. All arithmetic up to comparison and display is exact. This checks point
estimates, not generation, labeling, cost metadata, resampling or interval coverage.
"""

import json
import argparse
from hashlib import sha256
from collections import Counter
from fractions import Fraction
from itertools import chain, permutations, product
from math import isclose
from pathlib import Path
from statistics import mean

JOINED = Path("artifacts/reviewer/draft_eval/private/joined")
RELEASE = Path("studies/draft_eval/results")
SIZES = {"tabfact": 1700, "boolq": 1200}
READERS = range(3)
GEMMA = 1  # Second entry in the joined reader order.
SHARED = tuple((j, j, j) for j in READERS)
DISTINCT = tuple(permutations(READERS))
IID = tuple(product(READERS, repeat=3))
COMPARATORS = ("writer", "distributed", "random", "shared", "pooled", "gemma", "blind_panel")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def majority(panel):
    """A single missing required vote causes deferral, even for a settled majority."""
    return None if None in panel else int(sum(panel) >= 2)


def panels(grid, choices):
    return [tuple(grid[i][j] for i, j in enumerate(assignment)) for assignment in choices]


def mass(decisions, truth):
    n = len(decisions)
    correct = Fraction(decisions.count(truth), n)
    defer = Fraction(decisions.count(None), n)
    return {"correct": correct, "incorrect": 1 - correct - defer, "defer": defer}


def review(grid, choices, truth):
    return mass([majority(v) for v in panels(grid, choices)], truth)


def controlled(signals, truth):
    """Enumerate eight error vectors. At p=1/4 each has integer weight out of 64."""
    independent = []
    shared = []
    for errors in product((0, 1), repeat=3):
        vote = majority([signals[i][truth ^ e] for i, e in enumerate(errors)])
        wrong = sum(errors)
        independent.extend([vote] * 3 ** (3 - wrong))
        if wrong in (0, 3):
            shared.extend([vote] * (3 if wrong == 0 else 1))
    return {"independent": mass(independent, truth), "shared": mass(shared, truth)}


def direct(row):
    """A grid has readers as rows and draft slots as columns. Never deduplicate slots."""
    truth, drafts, grid, blind = (row[k] for k in ("label", "drafts", "votes", "blind"))
    signals = row["signals"]
    require(len(drafts) == len(blind) == len(grid) == len(signals) == 3, "Unexpected roster")
    require(all(len(v) == 3 for v in grid), "Unexpected natural grid")
    require(all(len(s) == 2 for s in signals), "Unexpected advice grid")
    values = chain(drafts, blind, [row["pooled"]], *grid, *signals)
    require(truth in (0, 1) and all(v in (0, 1, None) for v in values), "Unexpected verdict")
    valid = None not in drafts
    for j in READERS:
        if drafts[j] is None:
            require(all(v[j] is None for v in grid), "Review of unavailable draft")
    disputed = valid and len(set(drafts)) > 1
    outcomes = {
        "writer": mass([majority(drafts)], truth),
        "distributed": review(grid, DISTINCT, truth),
        "shared": review(grid, SHARED, truth),
        "iid": review(grid, IID, truth),
        "one_reader": mass([majority(v) for v in grid], truth),
        "copy": mass(drafts, truth),
        "blind_panel": mass([majority(blind)], truth),
        "gemma": mass([blind[GEMMA]], truth),
        "pooled": mass([row["pooled"] if valid else None], truth),
    }
    outcomes["adaptive"] = outcomes["distributed" if disputed else "writer"]
    return {
        "valid": valid,
        "disputed": disputed,
        "complete": all(None not in v for v in grid),
        "policies": outcomes,
        "advice": controlled(signals, truth),
        "advice_complete": all(None not in s for s in signals),
        "grid": grid,
        "truth": truth,
    }


def contrast(differences):
    return {
        "n": len(differences),
        "gain_pp": 100 * mean(differences),
        "helped": sum(d > 0 for d in differences),
        "hurt": sum(d < 0 for d in differences),
        "unchanged": differences.count(0),
    }


def correct(case, policy):
    return case["policies"][policy]["correct"]


def bounds(case):
    """Complete each missing cell once per fill, preserving it across assignments."""
    flat = list(chain.from_iterable(case["grid"]))
    missing = [i for i, vote in enumerate(flat) if vote is None]
    if not missing:
        delta = correct(case, "distributed") - correct(case, "shared")
        return delta, delta
    effects = []
    for fill in product((0, 1), repeat=len(missing)):
        for i, bit in zip(missing, fill, strict=True):
            flat[i] = bit
        grid = [flat[3 * i : 3 * i + 3] for i in READERS]
        a, b = (review(grid, choices, case["truth"]) for choices in (DISTINCT, SHARED))
        effects.append(a["correct"] - b["correct"])
    return min(effects), max(effects)


def natural(cases):
    for i in READERS:
        require(
            Counter(a[i] for a in DISTINCT) == Counter(a[i] for a in SHARED * 2),
            "Draft exposure differs across schemes",
        )
    complete = [c for c in cases if c["complete"]]
    individual = [0, 0, 0]
    all_right = all_wrong = 0
    differences, rescued, spoiled, copies = [], [], [], []
    for c in complete:
        grid, truth = c["grid"], c["truth"]
        separate, same = panels(grid, DISTINCT), panels(grid, SHARED) * 2
        for i in READERS:
            require(
                Counter(v[i] for v in separate) == Counter(v[i] for v in same),
                "A reader's marginal exposure changed",
            )
            individual[i] += sum(v[i] == truth for v in separate)
        right = separate.count((truth,) * 3) - same.count((truth,) * 3)
        wrong = separate.count((1 - truth,) * 3) - same.count((1 - truth,) * 3)
        delta = correct(c, "distributed") - correct(c, "shared")
        require(6 * delta == wrong - right, "Unanimity identity failed")
        all_right += right
        all_wrong += wrong
        differences.append(delta)
        writer, reviewed = correct(c, "writer"), correct(c, "distributed")
        rescued.append((1 - writer) * reviewed)
        spoiled.append(writer * (1 - reviewed))
        copies.append(writer - correct(c, "copy"))
    n = len(complete)
    histogram = Counter(int(6 * d) for d in differences)
    intervals = [bounds(c) for c in cases]
    copy_adjusted = [d - w for d, w in zip(differences, copies, strict=True)]
    names = {
        "distinct": "distributed",
        "shared": "shared",
        "iid": "iid",
        "one_reader": "one_reader",
    }
    return {
        "primary": {"complete": n, "nonzero": n - histogram[0]},
        "natural": {
            "histogram": {str(k): v for k, v in sorted(histogram.items())},
            "correct_individuals": [Fraction(a, 6 * n) for a in individual],
            "corrected_versus_majority": mean(rescued),
            "spoiled_versus_majority": mean(spoiled),
            "writer_minus_copy": contrast(copies),
            "routing_minus_copy": contrast(copy_adjusted),
        },
        "reference": {
            "groups": len(cases),
            "incomplete": len(cases) - n,
            "primary_distinct_minus_shared": contrast(differences),
            "absolute_gain_ceiling_pp": 100 * mean(map(abs, differences)),
            "complete_majority_agreement": {
                k: mean(correct(c, policy) for c in complete) for k, policy in names.items()
            },
            "all_item_binary_completion_bounds_pp": [
                100 * mean(v) for v in zip(*intervals, strict=True)
            ],
            "unanimity_identity": {
                "change_all_right_pp": Fraction(100 * all_right, 6 * n),
                "change_all_wrong_pp": Fraction(100 * all_wrong, 6 * n),
            },
        },
    }


def average(cases, family, policy):
    results = [c[family][policy] for c in cases]
    return {key: mean(r[key] for r in results) for key in results[0]}


def matched_random(writer, distributed, rate):
    return {k: (1 - rate) * writer[k] + rate * distributed[k] for k in writer}


def strata(cases, disputed):
    group = [c for c in cases if c["valid"] and c["disputed"] == disputed]
    counts = Counter()
    for c in group:
        reviewed = c["policies"]["distributed"]
        if correct(c, "writer"):
            counts["spoiled"] += reviewed["incorrect"]
            counts["lost_to_deferral"] += reviewed["defer"]
        else:
            counts["writer_error"] += 1
            counts["rescued"] += reviewed["correct"]
            counts["error_to_deferral"] += reviewed["defer"]
    counts["net"] = counts["rescued"] - counts["spoiled"] - counts["lost_to_deferral"]
    return {
        "n": len(group),
        **{
            key: {
                "all": {"mean": Fraction(value, len(cases))},
                "among": {"mean": Fraction(value, len(group))},
            }
            for key, value in counts.items()
        },
    }


def estimates(values):
    return {k: {"mean": v} for k, v in values.items()}


def operational(cases):
    valid = sum(c["valid"] for c in cases)
    disputes = sum(c["disputed"] for c in cases)
    rate = Fraction(disputes, valid) if valid else Fraction(0)
    totals = {k: average(cases, "policies", k) for k in cases[0]["policies"]}
    totals["random"] = matched_random(totals["writer"], totals["distributed"], rate)
    for values in totals.values():
        require(sum(values.values()) == 1, "Incomplete policy mass")
        values["coverage"] = 1 - values["defer"]
        values["conditional"] = values["correct"] / values["coverage"]
    adaptive = totals["adaptive"]
    contrasts = {k: {m: adaptive[m] - totals[k][m] for m in adaptive} for k in COMPARATORS}
    groups = {"disputed": strata(cases, True), "unanimous": strata(cases, False)}
    require(
        contrasts["writer"]["correct"] == groups["disputed"]["net"]["all"]["mean"]
        and contrasts["distributed"]["correct"] == -groups["unanimous"]["net"]["all"]["mean"],
        "Adaptive transition identity failed",
    )
    return {
        "n": len(cases),
        "valid": valid,
        "disputed": disputes,
        "rate": {"mean": rate},
        "totals": {k: estimates(v) for k, v in totals.items()},
        "comparisons": {k: estimates(v) for k, v in contrasts.items()},
        "strata": groups,
    }


def matched(cases):
    output = {}
    for k in COMPARATORS:
        eligible = [
            c for c in cases if c["complete"] and (k == "random" or not c["policies"][k]["defer"])
        ]
        a = mean(correct(c, "adaptive") for c in eligible)
        if k == "random":
            rate = Fraction(sum(c["disputed"] for c in eligible), len(eligible))
            b = matched_random(
                average(eligible, "policies", "writer"),
                average(eligible, "policies", "distributed"),
                rate,
            )["correct"]
        else:
            b = mean(correct(c, k) for c in eligible)
        output[k] = {
            "n": len(eligible),
            "adaptive": a,
            "comparator": b,
            "effect": {"gain_pp": 100 * (a - b)},
        }
    return output


def advice(cases):
    complete = [c for c in cases if c["advice_complete"]]
    result = {"p": Fraction(1, 4)}
    for name in ("independent", "shared"):
        values = average(cases, "advice", name)
        result[name] = {
            "complete_accuracy": average(complete, "advice", name)["correct"],
            **estimates(values),
        }
    result["complete_gain"] = contrast(
        [c["advice"]["independent"]["correct"] - c["advice"]["shared"]["correct"] for c in complete]
    )
    result["operational_gain"] = {
        "mean": result["independent"]["correct"]["mean"] - result["shared"]["correct"]["mean"]
    }
    return result


def verify(actual, reported, field=""):
    """Compare only reproduced statistics. Fail on absent fields or unequal lists."""
    if isinstance(actual, dict):
        return sum(verify(v, reported[k], f"{field}.{k}") for k, v in actual.items())
    if isinstance(actual, list):
        return sum(verify(a, b, field) for a, b in zip(actual, reported, strict=True))
    require(isclose(actual, reported, rel_tol=0, abs_tol=1e-10), f"Disagreement at {field}")
    return 1


def recount(name, compact=False):
    source = JOINED / f"{name}.jsonl"
    summary = json.loads((RELEASE / "summary.json").read_text())
    require(
        sha256(source.read_bytes()).hexdigest() == summary["access"]["signed"][name],
        "Wrong sealed join",
    )
    with source.open() as stream:
        cases = [direct(json.loads(line)) for line in stream]
    require(len(cases) == SIZES[name], "Unexpected cohort size")
    result = {
        "n": len(cases),
        **natural(cases),
        "operational": operational(cases),
        "matched": matched(cases),
    }
    p25 = advice(cases)
    result["reference"]["stress_p25_independent_minus_shared"] = p25["complete_gain"]
    released = json.loads((RELEASE / f"{name}.json").read_text())
    published_p25 = next(item for item in released["advice"]["curve"] if item["p"] == 0.25)
    require(
        result["natural"]["histogram"] == released["natural"]["histogram"], "Histogram mismatch"
    )
    checks = verify(result, released) + verify(p25, published_p25, "advice_p25")
    if compact:
        # Supplemental sufficient counts for verifying partial identification
        # without giving out source-linked responses or individual judgments.
        fills = Counter()
        for c in cases:
            if not c["complete"]:
                lo, hi = (6 * x for x in bounds(c))
                require(lo.denominator == hi.denominator == 1, "Nonintegral endpoints")
                fills[f"{lo},{hi}"] += 1
        return {
            "verified_fields": checks,
            "aggregate_sha256": sha256((RELEASE / f"{name}.json").read_bytes()).hexdigest(),
            "incomplete_grid_bounds_sixths": dict(sorted(fills.items())),
        }
    return {"verified_fields": checks, **result, "advice_p25": p25}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--compact", action="store_true")
    compact = cli.parse_args().compact
    print(json.dumps({name: recount(name, compact) for name in SIZES}, indent=2, default=float))
