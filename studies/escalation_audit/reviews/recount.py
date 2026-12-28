"""Scalar audit of EA1's two development pilots. No study or investigator code imports."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import struct
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from statistics import NormalDist, fmean, pstdev, quantiles, stdev, variance

import numpy as np

DEFAULT_DIRECTORY = (
    Path(__file__).resolve().parents[3] / "artifacts/reviewer/bridge_audit/Bridge_Audit"
)
PANELS = ((0, 1, 2), (3, 4, 5), (1, 5))
HEADER = (
    "index",
    "ground_truth",
    "prediction_gemma3_12b",
    "prediction_qwen3_32b",
    "prediction_gpt35_turbo",
    "prediction_gemini25_flash",
    "prediction_claude35_haiku",
    "prediction_gpt_4o",
)
PILOTS = {
    "strategyqa": (731310, 1603, ("False", "True"), ("no", "yes")),
    "mmlu": (731311, 1534, tuple("0123"), tuple("abcd")),
}
TRIALS = 10_000
Z = 1.96  # Rounded for the replay intervals only.
type Votes = tuple[int | None, ...]


def release(votes: Votes) -> int | None:
    """All members must issue the same valid option."""
    return votes[0] if len(set(votes)) == 1 else None


def feedback(arm: int, votes: Votes, label: int | None) -> int:
    """Only the assigned panel, zero-based answers and a mandatory review label."""
    if arm not in (0, 1, 2) or len(votes) != len(PANELS[arm]):
        raise ValueError("Wrong panel size or arm")
    if release(votes) is not None:
        if label is not None:
            raise ValueError("Unsealed automatic reference")
        return 0
    if label is None:
        raise ValueError("Missing escalation reference")

    def loss(vote):
        return int(vote is not None and vote != label)

    if arm == 0:
        return loss(votes[1])
    if arm == 1:
        return -loss(votes[2])
    return loss(votes[1]) - loss(votes[0])


def masked(arm: int, votes: Votes, key: int) -> tuple[bool, int]:
    """The simulator reveals the key only on a handoff."""
    handoff = release(votes) is None
    return handoff, feedback(arm, votes, key if handoff else None)


def exhaustive_check(classes: int) -> int:
    """Check all possible references, including changes behind a sealed action."""
    checked = 0
    for roles in product((None, *range(classes)), repeat=6):
        panels = tuple(tuple(roles[j] for j in group) for group in PANELS)
        issues = [all(v is not None and v == p[0] for v in p) for p in panels]
        for key in range(classes):
            actual = 0
            for i, panel in enumerate(panels):
                handoff, score = masked(i, panel, key)
                if handoff == issues[i] or (issues[i] and score != 0):
                    raise ArithmeticError("Incorrect routing or sealed feedback")
                actual += score
            old, new = (int(issues[i] and panels[i][0] != key) for i in (0, 1))
            oracle = new - old
            if actual != oracle:
                raise ArithmeticError("Pointwise disagreement")
            checked += 1
    return checked


def read_pilot(directory: Path, task: str) -> list[tuple[int, Votes]]:
    _, expected, keys, answers = PILOTS[task]
    decode = {v: i for i, v in enumerate(answers)} | {"invalid": None}
    seen = set()
    rows = []
    with (directory / f"{task}_votes.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != HEADER:
            raise ValueError("Wrong six-role order")
        for index, key, *votes in reader:
            if not index or index in seen or len(votes) != 6 or key not in keys:
                raise ValueError("Invalid source, ballot count or reference")
            if any(vote not in decode for vote in votes):
                raise ValueError("Unexpected reduced prediction")
            seen.add(index)
            rows.append((keys.index(key), tuple(decode[vote] for vote in votes)))
    if len(seen) != expected:
        raise ValueError("Pilot size mismatch")
    return rows


@dataclass(frozen=True)
class Arm:
    count: int
    handoffs: int
    total: int
    squares: int

    @property
    def var_mean(self):
        n = self.count
        return (n * self.squares - self.total**2) / (n * n * (n - 1))


def moments(visible, assigned) -> Arm:
    """Count only the allocated feedback states for one panel."""
    counts = Counter(map(visible.__getitem__, assigned))
    plus = counts[True, 1]
    minus = counts[True, -1]
    n = len(assigned)
    return Arm(n, n - counts[False, 0], plus - minus, plus + minus)


def finite_sd(columns, sizes):
    """Permutation variance via pair contrasts of rescaled scores, exact until sqrt."""
    n = sum(sizes)
    var = Fraction(0)
    for i, j in combinations(range(3), 2):
        a, b = sizes[i], sizes[j]
        contrasts = [b * u - a * v for u, v in zip(columns[i], columns[j], strict=True)]
        ss = n * sum(x * x for x in contrasts) - sum(contrasts) ** 2
        var += Fraction(ss, n * n * (n - 1) * a * b)
    return math.sqrt(var)


def check_partitions(columns):
    """Enumerate all 210 assignments of seven evenly spaced rows to arms of 3, 2, 2."""
    sample = [[col[i * len(col) // 7] for i in range(7)] for col in columns]
    estimates = []
    for old in combinations(range(7), 3):
        remaining = set(range(7)).difference(old)
        for new in combinations(remaining, 2):
            groups = old, new, remaining.difference(new)
            estimates.append(
                sum(
                    Fraction(sum(col[i] for i in group), len(group))
                    for col, group in zip(sample, groups, strict=True)
                )
            )
    if sum(estimates) / len(estimates) != Fraction(sum(map(sum, sample)), 7):
        raise ArithmeticError("Enumerated design mean disagrees")
    if not math.isclose(pstdev(estimates), finite_sd(sample, (3, 2, 2)), abs_tol=1e-14):
        raise ArithmeticError("Enumerated design variance disagrees")
    return len(estimates)


def allocations(tables, sizes, seed):
    """Compute the estimates without a target or any automatic reference."""
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    a, b, _ = sizes
    scale = math.lcm(*sizes)
    for _ in range(TRIALS):
        order = rng.permutation(n).tolist()
        assigned = order[:a], order[a : a + b], order[a + b :]
        stats = [
            moments(table, ids) for table, ids in zip(tables, assigned, strict=True)
        ]
        estimate = sum(s.total * (scale // s.count) for s in stats) / scale
        se = math.sqrt(sum(s.var_mean for s in stats))
        yield stats, estimate, se


def simulate(tables, sizes, delta, seed):
    """Compare each estimate and confidence interval to the finite-bank oracle."""
    estimates, labels, ses = [], [], []
    correct_sign = correct = wrong = covered = 0
    first = {}
    for t, (stats, estimate, se) in enumerate(allocations(tables, sizes, seed)):
        lo, hi = estimate - Z * se, estimate + Z * se
        estimates.append(estimate)
        ses.append(se)
        labels.append(sum(s.handoffs for s in stats))
        if not t:
            first = {
                "sums": [s.total for s in stats],
                "squares": [s.squares for s in stats],
                "handoffs": [s.handoffs for s in stats],
                "estimate": estimate,
                "se": se,
                "interval": [lo, hi],
            }
        correct_sign += estimate * delta > 0
        correct += (hi < 0 and delta < 0) or (lo > 0 and delta > 0)
        wrong += (hi < 0 and delta > 0) or (lo > 0 and delta < 0)
        covered += lo <= delta <= hi

    cuts = quantiles(estimates, n=40, method="inclusive")
    return {
        "seed": seed,
        "allocations": TRIALS,
        "sizes": sizes,
        "first": first,
        "mean": fmean(estimates),
        "sd": stdev(estimates),
        "percentiles": [cuts[0], cuts[-1]],
        "mean_handoffs": fmean(labels),
        "mean_se": fmean(ses),
        "correct_sign": correct_sign / TRIALS,
        "ties": estimates.count(0.0) / TRIALS,
        "correct_decisive": correct / TRIALS,
        "wrong_decisive": wrong / TRIALS,
        "inconclusive": (TRIALS - correct - wrong) / TRIALS,
        "coverage": covered / TRIALS,
    }


def recount(directory: Path, task: str) -> dict:
    rows = read_pilot(directory, task)
    n = len(rows)
    sizes = [n // 3 + int(i < n % 3) for i in range(3)]
    calls = sum(len(group) * m for group, m in zip(PANELS, sizes, strict=True))
    m = calls // 6
    digest = hashlib.sha256()
    invalid = [
        col.count(None) for col in zip(*(votes for _, votes in rows), strict=True)
    ]
    tables = [[], [], []]
    wrong = [0] * 3
    deltas = []
    changed = conflict = both_review = 0
    for key, votes in rows:
        digest.update(struct.pack("7b", key, *(-1 if v is None else v for v in votes)))
        actions = []
        errors = []
        for i, group in enumerate(PANELS):
            panel = tuple(votes[j] for j in group)
            tables[i].append(masked(i, panel, key))
            action = release(panel)
            actions.append(action)
            errors.append(int(action not in (None, key)))
            wrong[i] += errors[-1]
        deltas.append(errors[1] - errors[0])
        if actions[0] != actions[1]:
            changed += 1
            conflict += None not in actions[:2]
        elif actions[0] is None:
            both_review += 1
    columns = [[x for _, x in states] for states in tables]
    if list(map(sum, zip(*columns, strict=True))) != deltas:
        raise ArithmeticError("Pilot identity failed")
    handoffs = [sum(h for h, _ in states) for states in tables]
    exposure = [a * b / n for a, b in zip(sizes, handoffs, strict=True)]
    delta = sum(deltas) / n
    coefficient = 3 * sum(map(variance, columns))
    zsum = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)
    return {
        "sources": n,
        "calls": calls,
        "decoded_sha256": digest.hexdigest(),
        "invalid": invalid,
        "wrong": wrong,
        "handoffs": handoffs,
        "risk": [w / n for w in wrong],
        "conditional_error": [
            w / (n - h) for w, h in zip(wrong, handoffs, strict=True)
        ],
        "totals": list(map(sum, columns)),
        "delta": delta,
        "finite_sd": finite_sd(columns, sizes),
        "enumerated_partitions": check_partitions(columns),
        "expected_handoffs": math.fsum(exposure),
        "expected_handoffs_by_arm": exposure,
        "bridge_excess_vs_old_per_arrival": (wrong[2] - wrong[0]) * sizes[2] / n**2,
        "paired": {
            "sources": m,
            "calls": 6 * m,
            "changed": changed,
            "conflicts": conflict,
            "both_review": both_review,
            "labels": changed * m / n,
            "extra_labels": conflict * m / n,
            "all_handoffs_and_conflicts": (changed + both_review) * m / n,
            "finite_sd": math.sqrt(variance(deltas) * (n - m) / (m * n)),
        },
        "coefficient": coefficient,
        "planning": {
            str(d): 3 * math.ceil(coefficient * (1000 * zsum / d) ** 2 / 3)
            for d in (5, 10, 20, 30)
        },
        "simulation": simulate(tables, sizes, delta, PILOTS[task][0]),
    }


def reference_schema(result, binary_cases):
    """Convert units and names for comparison against the investigator's output."""
    s, pair = result["simulation"], result["paired"]
    first = s["first"]
    arms = {}
    for i, name in enumerate(("old", "new", "link")):
        h = result["handoffs"][i]
        arms[name] = {"handoff": h, "automatic": result["sources"] - h}
        if name != "link":
            arms[name].update(
                wrong_automatic=result["wrong"][i],
                per_1000_incoming=1000 * result["risk"][i],
                error_percent_given_auto=100 * result["conditional_error"][i],
            )
    return {
        "n": result["sources"],
        "seed": s["seed"],
        "trials": s["allocations"],
        "sizes": s["sizes"],
        "vote_calls_per_trial": result["calls"],
        "models": [x.removeprefix("prediction_") for x in HEADER[2:]],
        "arms": arms,
        "invalid_vote_counts": result["invalid"],
        "target_new_minus_old_per_1000": 1000 * result["delta"],
        "first_trial": {
            "escalation_labels_by_arm": first["handoffs"],
            "signed_sum_by_arm": first["sums"],
            "estimate_per_1000": 1000 * first["estimate"],
            "approx_95_interval_per_1000": [1000 * x for x in first["interval"]],
        },
        "randomized_replay": {
            "mean_per_1000": 1000 * s["mean"],
            "sd_per_1000": 1000 * s["sd"],
            "exact_randomization_sd_per_1000": 1000 * result["finite_sd"],
            "allocation_percentiles_2_5_97_5_per_1000": [
                1000 * x for x in s["percentiles"]
            ],
            "correct_strict_direction_fraction": s["correct_sign"],
            "approx_interval_covers_finite_target": s["coverage"],
            "interval_excludes_zero_in_true_direction": s["correct_decisive"],
            "mean_escalation_labels": s["mean_handoffs"],
        },
        "paired_six_vote_comparator": {
            "random_subsample_size_at_same_call_budget": pair["sources"],
            "votes": pair["calls"],
            "finite_population_exact_sd_per_1000": 1000 * pair["finite_sd"],
            "expected_labels_for_differing_actions_only": pair["labels"],
            "expected_both_release_different_answers_labels": pair["extra_labels"],
        },
        "iid_planning_only": {
            "equal_arm_variance_coefficient": result["coefficient"],
            "approx_n_80pct_2sided_5pct_by_shift_per_1000": result["planning"],
        },
        "exact_cases_checked": binary_cases,
        "input_digest_int8_rows_y_then_votes": result["decoded_sha256"],
    }


def compare(actual, expected, path: str) -> int:
    """Require equal schema, scalar types and values. Count checked leaves."""
    if type(actual) is not type(expected):
        raise ValueError(f"Type mismatch at {path}")
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Fields differ at {path}")
        return sum(compare(v, expected[k], f"{path}.{k}") for k, v in actual.items())
    if isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError(f"Length mismatch at {path}")
        return sum(
            compare(v, expected[i], f"{path}[{i}]") for i, v in enumerate(actual)
        )
    if isinstance(actual, float):
        match = math.isclose(actual, expected, rel_tol=0, abs_tol=1e-11)
    else:
        match = actual == expected
    if not match:
        raise ValueError(f"Mismatch at {path}")
    return 1


def audit(directory: Path | str = DEFAULT_DIRECTORY) -> dict:
    """Recompute both banks before opening either reference. Raise on any mismatch."""
    directory = Path(directory)
    results = {task: recount(directory, task) for task in PILOTS}
    binary_cases = exhaustive_check(2)
    four_cases = exhaustive_check(4)
    checks = {}
    for task, result in results.items():
        reference = json.loads((directory / f"{task}.json").read_text(encoding="utf-8"))
        checks[task] = compare(reference_schema(result, binary_cases), reference, task)
    return {
        "identity_cases": {"binary": binary_cases, "four_class": four_cases},
        "checked_fields": checks,
        **results,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
