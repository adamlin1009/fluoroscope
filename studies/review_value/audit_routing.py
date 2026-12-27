"""Independent replay of natural-format routing on the *first* three drafts.

Call audit(rows, production) only on the local, authorized post-seal join.
No data loading, model fitting, reference scorer or production analysis imports.
All returned quantities are aggregates. Fixtures use invented rows.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby, permutations
from math import fsum, isclose, isfinite

import numpy as np

TRANSFER = ("ruletaker", "scitail", "semtab")
WRITERS = ("olmo", "qwen")
BUDGETS = (1, 5, 10, 20, 50, 100)
AXES = ("value", "risk", "disagreement", "random")
COMPARISONS = (
    ("value", "risk"),
    ("value", "disagreement"),
    ("value", "random"),
    ("value", "never"),
    ("risk", "never"),
    ("value", "always"),
)
WORK = ("calls", "input", "output", "cached", "seconds", "usd")
EVENTS = (
    "detected",
    "corrected",
    "spoiled",
    "lost",
    "error_deferred",
    "panel_wrong",
    "panel_defer",
    "net",
)
SEED = 730109
CPU_USD_PER_S = 0.00001754


@dataclass
class _Case:
    group: str
    scores: dict[str, float]  # Empty on an invalid writer triple.
    base: dict[str, float]
    change: dict[str, float]
    gain6: int  # Signed count of changes to correctness across six assignments.
    bounds6: tuple[int, int]  # Gain under the worst and best common binary fills.


def _number(x, *, nonnegative=False):
    if type(x) not in (int, float) or not isfinite(x) or (nonnegative and x < 0):
        raise ValueError("Bad score or cost")
    return x


def _outcome(votes, label):
    if any(v is not None and (type(v) is not int or v not in (0, 1)) for v in votes):
        raise ValueError("Bad vote")
    if None in votes:
        return "defer"
    return "correct" if votes.count(label) >= 2 else "wrong"


def _work(chains):
    # All three chains launch. Retries within a chain are serial.
    if any(
        any(type(c[k]) is not int for k in WORK[:4]) or c["calls"] < 1 or c["cached"] > c["input"]
        for c in chains
    ):
        raise ValueError("Invalid dispatch ledger")
    result = {k: fsum(_number(c[k], nonnegative=True) for c in chains) for k in WORK}
    result["latency"] = max(c["seconds"] for c in chains)
    result["nominal"] = 3
    return result


def _case(row):
    label = row["label"]
    if type(label) is not int or label not in (0, 1):
        raise ValueError("Bad reference")
    cost = row["cost"]
    draft = [row["drafts"][j] for j in range(3)]
    writer = _outcome(draft, label)
    base = _work([cost["drafts"][j] for j in range(3)])
    base[writer] = 1
    if writer == "defer":
        if row["pred"] is not None or row.get("feature_s", 0) or row.get("feature_wall_s", 0):
            raise ValueError("Invalid triple received a prediction")
        return _Case(row["group"], {}, base, {}, 0, (0, 0))

    if not isinstance(row["pred"], dict) or not {"value", "risk"}.issubset(row["pred"]):
        raise ValueError("Missing prediction on valid triple")
    scores = {key: _number(row["pred"][key]) for key in ("value", "risk")}
    scores.update(disagreement=int(len(set(draft)) == 2), random=0)
    base["feature_s"] = _number(row["feature_s"], nonnegative=True)
    base["feature_wall_s"] = _number(row.get("feature_wall_s", base["feature_s"]), nonnegative=True)

    outcomes, work = [], []
    low = high = -6 * int(writer == "correct")
    for order in permutations(range(3)):
        votes = [row["reads"][i][j] for i, j in enumerate(order)]
        outcomes.append(_outcome(votes, label))
        low += votes.count(label) >= 2
        high += votes.count(1 - label) < 2
        work.append(_work([cost["reads"][i][j] for i, j in enumerate(order)]))
    change = {k: fsum(w[k] for w in work) / 6 for k in work[0]}
    for state in ("correct", "wrong", "defer"):
        change[state] = outcomes.count(state) / 6 - int(writer == state)
    gain6 = outcomes.count("correct") - 6 * int(writer == "correct")
    change["reviewed"] = 1
    transitions = {
        "detected": int(writer == "wrong"),
        "corrected": outcomes.count("correct") / 6 if writer == "wrong" else 0,
        "spoiled": outcomes.count("wrong") / 6 if writer == "correct" else 0,
        "lost": outcomes.count("defer") / 6 if writer == "correct" else 0,
        "error_deferred": outcomes.count("defer") / 6 if writer == "wrong" else 0,
        "panel_wrong": outcomes.count("wrong") / 6,
        "panel_defer": outcomes.count("defer") / 6,
        "net": gain6 / 6,
    }
    for k, v in transitions.items():
        change[k] = v
        change["unanimous_" + k] = v if not scores["disagreement"] else 0
    return _Case(row["group"], scores, base, change, gain6, (low, high))


def _cohort(rows):
    tasks = defaultdict(lambda: {w: {} for w in WRITERS})
    pairs, strata = {}, {}
    for row in rows:
        item, corpus, group, writer = (row[k] for k in ("id", "corpus", "group", "writer"))
        if not all(type(x) is str and x for x in (item, corpus, group)):
            raise ValueError("Bad identity")
        if corpus not in (*TRANSFER, "tabfact", "boolq", "stints") or writer not in WRITERS:
            raise ValueError("Unknown corpus or writer")
        family = row["family"] if corpus == "stints" else ""
        if strata.setdefault(group, (corpus, family)) != (corpus, family):
            raise ValueError("Source crosses strata")
        key = (corpus, group, row["label"])
        if pairs.setdefault(item, key) != key:
            raise ValueError("Unpaired item, source or reference")
        bank = tasks[corpus][writer]
        if item in bank:
            raise ValueError("Duplicated writer on an item")
        bank[item] = _case(row)
    if not tasks or any(t["olmo"].keys() != t["qwen"].keys() for t in tasks.values()):
        raise ValueError("Expected both writers for every item")
    return tasks, strata


def _rank(cases, axis):
    eligible = [i for i, case in enumerate(cases) if case.scores]

    def score(i):
        return cases[i].scores[axis]

    order = sorted(eligible, key=score, reverse=True)
    return [list(block) for _, block in groupby(order, key=score)]


def _allocation(blocks, n, budget):
    # Integer hundredths of an input avoid rounding the target on small rosters.
    remaining = budget * sum(map(len, blocks))
    probabilities = [0.0] * n
    for block in blocks:
        units = min(remaining, 100 * len(block))
        for i in block:
            probabilities[i] = units / (100 * len(block))
        remaining -= units
        if remaining == 0:
            break
    return probabilities


def _point(cases, baseline, selected, learned):
    totals = baseline.copy()
    for case, p in zip(cases, selected, strict=True):
        if p:
            for key, v in case.change.items():
                totals[key] += p * v
    if not learned:
        totals["feature_s"] = totals["feature_wall_s"] = 0
    totals["usd"] += CPU_USD_PER_S * totals["feature_s"]
    totals["latency"] += totals["feature_wall_s"]
    means = {k: v / len(cases) for k, v in totals.items()}
    means["coverage"] = means["correct"] + means["wrong"]
    means["accuracy"] = means["correct"] / means["coverage"] if means["coverage"] else None
    means["tokens"] = means["input"] + means["output"]
    means["retries"] = means["calls"] - means["nominal"]
    means["cache_fraction"] = means["cached"] / means["input"] if means["input"] else None
    means["net_per_review"] = means["net"] / means["reviewed"] if means["reviewed"] else None
    return means


def _targeting(cases):
    picks = {axis: _allocation(_rank(cases, axis), len(cases), 10) for axis in ("value", "risk")}
    delta = [p - q for p, q in zip(picks["value"], picks["risk"], strict=True)]
    # For either sign of the routing difference, monotonicity makes the
    # extremum attainable by one common completion of all missing cells.
    bounds = [sorted(d * b / 6 for b in c.bounds6) for d, c in zip(delta, cases, strict=True)]
    active = [c.group for c, d in zip(cases, delta, strict=True) if c.gain6 and d]
    effects = defaultdict(list)
    for case, d in zip(cases, delta, strict=True):
        effects[case.group].append(d * case.gain6 / 6)
    return {
        "expected_common": fsum(picks["value"]) - fsum(max(d, 0) for d in delta),
        "independent_common": fsum(
            p * q for p, q in zip(picks["value"], picks["risk"], strict=True)
        ),
        "expected_only_value": fsum(max(d, 0) for d in delta),
        "expected_only_risk": fsum(max(-d, 0) for d in delta),
        "fractional_items": {k: sum(0 < q < 1 for q in v) for k, v in picks.items()},
        "different_inputs": sum(d != 0 for d in delta),
        "contributing_inputs": len(active),
        "contributing_groups": len(set(active)),
        "positive_groups": sum(max(v) > 1e-12 for v in effects.values()),
        "negative_groups": sum(min(v) < -1e-12 for v in effects.values()),
        "net_nonzero_groups": sum(abs(fsum(v)) > 1e-12 for v in effects.values()),
        "fill_limits": [fsum(b[i] for b in bounds) / len(cases) for i in (0, 1)],
        "attribution": {
            key: fsum(c.change.get(key, 0) * d for d, c in zip(delta, cases, strict=True))
            / len(cases)
            for key in EVENTS
        },
    }


def _resample(rng, reps, groups, strata):
    # A single multiplicity table is shared across writers and policies.
    draws = np.empty((reps, len(groups)), dtype=np.int32)
    start = 0
    for _, group_iter in groupby(groups, key=strata.get):
        size = len(list(group_iter))
        p = np.full(size, 1 / size)
        for i in range(0, reps, 128):
            count = min(128, reps - i)
            draws[i : i + count, start : start + size] = rng.multinomial(size, p, size=count)
        start += size
    return draws


def _bootstrap(cases, source, counts, blocks, denominator):
    """Trace cumulative changes in correctness at ends of equal-score blocks.

    Linear interpolation at the review quota gives the exact expected gain.
    An absent block has zero horizontal and vertical increments. Remove it
    before interpolation. The knots change under every source resample.
    """
    reps = len(counts)
    net = np.zeros((reps, len(BUDGETS)))
    if not blocks:
        return net
    order = [i for block in blocks for i in block]
    end = np.cumsum(list(map(len, blocks))) - 1
    gain6 = np.array([cases[i].gain6 for i in order], dtype=np.int64)
    fraction = np.array(BUDGETS) / 100
    for j in range(0, reps, 128):
        copies = counts[j : j + 128, source[order]]
        x = np.cumsum(copies, axis=1)[:, end]
        y = np.cumsum(copies * gain6, axis=1)[:, end]
        for k, (mass, gain) in enumerate(zip(x, y, strict=True), start=j):
            if not mass[-1]:
                continue
            knots = np.diff(mass, prepend=0) > 0
            net[k] = np.interp(fraction * mass[-1], np.r_[0, mass[knots]], np.r_[0, gain[knots]])
    return net / (6 * denominator[:, None])


def _interval(point, bootstrap):
    # Type 7 percentiles with positions (R - 1) / 40 and 39 (R - 1) / 40.
    ordered = np.sort(bootstrap)
    endpoints = []
    for rank in (1, 39):
        i, remainder = divmod(rank * (len(ordered) - 1), 40)
        left = ordered[i]
        right = ordered[i + 1] if remainder else left
        endpoints.append(float(left + (right - left) * remainder / 40))
    return [float(point), *endpoints]


def _quantile_bands(values):
    """Monte Carlo uncertainty in the two cutoffs, conditional on the joined bank.

    For a p-quantile, P[X < q] <= p <= P[X <= q]. Hence the two binomial
    tails give conservative bounds even when the bootstrap has large atoms.
    These pointwise bounds do not enter the registered percentile decision.
    """
    from scipy.stats import binom

    n = len(values)
    ordered = np.sort(values)
    a, b = map(int, binom.interval(0.95, n, 0.025))
    if a == 0 or b == n:
        return None
    result = {}
    for name, low, high in (("lower", a, b + 1), ("upper", n - b, n - a + 1)):
        result[name] = {
            "ranks_one_based": [low, high],
            "band_pp": [float(ordered[low - 1]), float(ordered[high - 1])],
        }
    return result


def _controls(cases, baseline, source, draws, denominator):
    """Recompute the natural disagreement rate in each resample."""
    split = [c.scores.get("disagreement", 0) for c in cases]
    positive = [int(c.scores.get("value", 0) > 0) for c in cases]
    columns = np.zeros((draws.shape[1], 5), dtype=np.int32)
    for i, c, s, p in zip(source, cases, split, positive, strict=True):
        columns[i] += [int(bool(c.scores)), s, c.gain6, s * c.gain6, p * c.gain6]
    valid, disputed, total, on_split, on_positive = np.vstack([columns.sum(0), draws @ columns]).T
    rate = disputed / np.maximum(valid, 1)
    scale = 100 / (6 * np.r_[len(cases), denominator])
    streams = {
        "disagreement_minus_never": on_split,
        "disagreement_minus_random": on_split - rate * total,
        "disagreement_minus_always": on_split - total,
        "positive_minus_never": on_positive,
        "always_minus_never": total,
    }
    matched = [float(rate[0]) if c.scores else 0 for c in cases]
    return {
        "never": _point(cases, baseline, [0] * len(cases), False),
        "disagreement": _point(cases, baseline, split, False),
        "rate_matched_random": _point(cases, baseline, matched, False),
        "positive": _point(cases, baseline, positive, True),
        "natural_pp": {
            k: _interval(x[0] * scale[0], x[1:] * scale[1:]) for k, x in streams.items()
        },
    }


def _writer(cases, groups, draws):
    index = {group: i for i, group in enumerate(groups)}
    source = np.array([index[c.group] for c in cases])
    denominator = draws @ np.bincount(source).astype(np.int32)
    keys = (
        *WORK,
        "nominal",
        "latency",
        "feature_s",
        "feature_wall_s",
        "correct",
        "wrong",
        "defer",
        "reviewed",
        *EVENTS,
        *("unanimous_" + key for key in EVENTS),
    )
    baseline = {k: fsum(c.base.get(k, 0) for c in cases) for k in keys}
    curves, gain = {}, {}
    for axis in AXES:
        blocks = _rank(cases, axis)
        curves[axis] = {}
        for budget in BUDGETS:
            selected = _allocation(blocks, len(cases), budget)
            curves[axis][str(budget)] = _point(cases, baseline, selected, axis in ("value", "risk"))
        point = [record["net"] for record in curves[axis].values()]
        reps = _bootstrap(cases, source, draws, blocks, denominator)
        gain[axis] = np.vstack([point, reps])
    gain["never"] = 0
    gain["always"] = gain["value"][:, -1:]
    contrasts = defaultdict(dict)
    for left, right in COMPARISONS:
        delta = 100 * (gain[left] - gain[right])
        for b, column in zip(BUDGETS, delta.T, strict=True):
            contrasts[str(b)][left + "_minus_" + right] = _interval(column[0], column[1:])
    transfer = 100 * (gain["value"] - gain["risk"])[:, BUDGETS.index(10)]
    return {
        "inputs": len(cases),
        "sources": len(groups),
        "valid": sum(bool(c.scores) for c in cases),
        "disputed": sum(c.scores.get("disagreement", 0) for c in cases),
        "complete": sum(bool(c.scores) and not c.change["panel_defer"] for c in cases),
        "curves": curves,
        "always": curves["random"]["100"],
        **_controls(cases, baseline, source, draws, denominator),
        "targeting": _targeting(cases),
        "contrasts_pp": dict(contrasts),
    }, transfer


def _recount(rows, reps, *, diagnostics=None):
    if type(reps) is not int or reps < 1:
        raise ValueError("Expected a positive resample count")
    tasks, strata = _cohort(rows)
    rng = np.random.default_rng(SEED)
    by_task, transfer = {}, {}
    for task, writers in sorted(tasks.items()):
        groups = sorted({c.group for c in writers["olmo"].values()}, key=lambda g: (strata[g], g))
        draws = _resample(rng, reps, groups, strata)
        by_task[task] = {}
        paired = {}
        for writer, bank in writers.items():
            by_task[task][writer], paired[writer] = _writer(
                [bank[i] for i in sorted(bank)], groups, draws
            )
        diff = paired["olmo"] - paired["qwen"]
        mean = (paired["olmo"] + paired["qwen"]) / 2
        by_task[task]["olmo_minus_qwen_pp"] = _interval(diff[0], diff[1:])
        by_task[task]["equal_writer_pp"] = _interval(mean[0], mean[1:])
        if task in TRANSFER:
            transfer[task] = paired["olmo"]
    result = {
        "reps": reps,
        "seed": SEED,
        "cpu_usd_per_s": CPU_USD_PER_S,
        "budgets_percent_valid": list(BUDGETS),
        "by_task": by_task,
        "primary_pp": None,
    }
    if len(transfer) == 3:
        # Pair within each task first. Every task has equal weight in every draw.
        macro = sum(transfer.values()) / 3
        result["primary_pp"] = _interval(macro[0], macro[1:])
        omit = {}
        for task in TRANSFER:
            reduced = sum(v for k, v in transfer.items() if k != task) / 2
            omit[task] = _interval(reduced[0], reduced[1:])
        result["primary_precision"] = {
            "bootstrap_sd_pp": float(np.std(macro[1:])),
            "nonzero_draws": int((np.abs(macro[1:]) > 1e-10).sum()),
            "leave_one_task_out_pp": omit,
        }
        if diagnostics is not None:
            diagnostics["primary_cutoff_monte_carlo"] = _quantile_bands(macro[1:])
    return result


def _differences(expected, observed, path):
    if isinstance(expected, dict):
        for key, value in expected.items():
            if not isinstance(observed, dict) or key not in observed:
                raise ValueError(f"Missing production field {path}.{key}")
            yield from _differences(value, observed[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(observed, (list, tuple)) or len(expected) != len(observed):
            raise ValueError(f"Bad production interval {path}")
        for i, value in enumerate(expected):
            yield from _differences(value, observed[i], f"{path}[{i}]")
    elif expected is None and observed is None:
        yield 0
    elif (
        expected is None
        or observed is None
        or not isclose(expected, _number(observed), abs_tol=1e-10, rel_tol=1e-11)
    ):
        raise ValueError(f"Routing discrepancy at {path}: audit {expected}, production {observed}")
    else:
        yield abs(expected - observed)


def audit(rows, production, reps=10_000):
    """Check the production report and return only aggregate evidence.

    Requires the same frozen roster and standard seed, CPU price and trial
    count as the main run. Extra production analyses are outside this check.
    """
    diagnostics = {}
    replay = _recount(rows, reps, diagnostics=diagnostics)
    if replay["by_task"].keys() != production["by_task"].keys():
        raise ValueError("Corpus set differs from production")
    differences = list(_differences(replay, production, "routing"))
    return {
        "seed": SEED,
        "reps": reps,
        "checks": len(differences),
        "max_abs_difference": max(differences),
        "budgets_pct": list(BUDGETS),
        "axes": list(AXES),
        "primary_pp": replay["primary_pp"],
        **diagnostics,
        "value_minus_risk_10_pp": {
            task: {
                writer: writers[writer]["contrasts_pp"]["10"]["value_minus_risk"]
                for writer in WRITERS
            }
            for task, writers in replay["by_task"].items()
        },
    }
