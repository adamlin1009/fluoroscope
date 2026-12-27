"""Expected deployment work from sealed call chains. No reference labels are needed.

See costs.md for the cost contract, stage boundaries, denominators and statistical units.
This module never reads or writes files, invokes a model, or changes a prediction.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations, product
from math import isfinite

import numpy as np

WRITERS = ("qwen", "olmo")
ORIGINAL = ("tabfact", "boolq")
NEW = ("semtab", "scitail", "ruletaker")
PUBLISHED = ORIGINAL + NEW
READERS = ("llama", "gemma", "mistral")
MODES = ("all20", "first3", "recovered", "first3_recovered")
PANELS = {
    "base": (0, 1, 2),
    "replace_llama": (3, 1, 2),
    "replace_gemma": (0, 3, 2),
    "replace_mistral": (0, 1, 3),
}
START = np.array(list(combinations(range(6), 3)))
REST = np.array([sorted(set(range(6)) - set(t)) for t in START])
PERMUTATIONS = tuple(permutations(range(3)))
INDEPENDENT = tuple(product(range(3), repeat=3))
CHAIN = ("calls", "input", "output", "cached", "seconds", "usd")
# Sum the work of every dispatched chain. Only the last column is a stage maximum.
WORK = (
    "calls",
    "input",
    "output",
    "cached",
    "seconds",
    "usd",
    "requests",
    "recovery_calls",
    "latency",
)
D = len(WORK)
LATENCY = D - 1
# Intervals cover the operational comparison and the equal-rate control.
KEY = (
    "review",
    "sample6",
    "sample5",
    "stop5",
    "writer3",
    "fresh_panel",
    "one_expert",
    "always_review",
)
CONDITIONAL = (*KEY, "always_shared", "shared_valid", "iid", "iid_valid")
INTERVALS = ("requests", "calls", "retries", "tokens", "latency", "usd")
POINT = (*WORK, "retries", "tokens", "uncached_input")


def _check_vote(v):
    if v is not None and (type(v) is not int or v not in (0, 1)):
        raise ValueError("Expected a binary or missing verdict")


def _leaf(c, skipped):
    if not isinstance(c, dict) or not all(k in c for k in CHAIN):
        raise ValueError("Incomplete cost record")
    a, i, o, h, t, u = (c[k] for k in CHAIN)
    if any(type(v) is not int or v < 0 for v in (a, i, o, h)):
        raise ValueError("Calls and token counts must be nonnegative integers")
    if h > i or any(type(x) not in (float, int) or not isfinite(x) or x < 0 for x in (t, u)):
        raise ValueError("Invalid cache count, service time or price")
    if skipped and any((a, i, o, h, t, u)):
        raise ValueError("A skipped review cannot incur work")
    if not skipped and not a:
        raise ValueError("Missing cost for an attempted chain")
    return (a, i, o, h, t, u, int(not skipped), 0, t)


def _reader(v, z, c, d, skipped):
    _check_vote(v)
    _check_vote(z)
    if skipped and (v is not None or z is not None):
        raise ValueError("Review without a writer draft")
    x = _leaf(c, skipped)
    y = _leaf(d, skipped)
    if v is not None and (v != z or x != y):
        raise ValueError("A successful natural verdict and its work must be retained")
    if y[0] == x[0] and (x != y or z != v):
        raise ValueError("Recovery needs a further attempt")
    if any(b < a for a, b in zip(x, y, strict=True)) or y[3] - x[3] > y[1] - x[1]:
        raise ValueError("Recovery costs must be cumulative")
    return x, (*y[:7], y[0] - x[0], y[-1])


def _shape(row, key, size):
    obj = row[key]
    if not isinstance(obj, list) or len(obj) != size:
        raise ValueError(f"Expected {size} entries for {key}")
    return obj


@dataclass
class _Bank:
    votes: np.ndarray  # Missing writer = -1
    drafts: np.ndarray
    reads: np.ndarray  # [natural/recovered, input, reader, slot, field]
    blind: np.ndarray  # [natural/recovered, input, reader, field]
    read_ok: np.ndarray
    blind_ok: np.ndarray
    selected: np.ndarray


def _bank(rows):
    n = len(rows)
    votes = np.empty((n, 6), dtype=np.int8)
    drafts = np.empty((n, 6, D))
    reads = np.zeros((2, n, 4, 6, D))
    blind = np.empty((2, n, 4, D))
    read_ok = np.zeros((2, n, 4, 6), dtype=bool)
    blind_ok = np.empty((2, n, 4), dtype=bool)
    selected = np.zeros(n, dtype=bool)
    for i, r in enumerate(rows):
        c = r["cost"]
        for obj in (r, c):
            _shape(obj, "drafts", 6)
            for k in ("reads", "recovered", "blind", "blind_recovered"):
                _shape(obj, k, 3)
        for j, v in enumerate(r["drafts"]):
            _check_vote(v)
            votes[i, j] = -1 if v is None else v
            drafts[i, j] = _leaf(c["drafts"][j], False)
        selected[i] = r["fourth"] is not None
        for obj in (r, c):
            for k in ("fourth", "fourth_recovered"):
                if selected[i]:
                    _shape(obj, k, 6)
                elif obj[k] is not None:
                    raise ValueError("Unexpected fourth-reader entry")
        for b in range(4):
            if b == 3:
                unaided = (r["solo"], r["solo_recovered"], c["solo"], c["solo_recovered"])
            else:
                unaided = tuple(
                    obj[key][b] for obj in (r, c) for key in ("blind", "blind_recovered")
                )
            blind[:, i, b] = _reader(*unaided, skipped=False)
            blind_ok[:, i, b] = [v is not None for v in unaided[:2]]
            if b == 3 and not selected[i]:
                continue
            if b == 3:
                advice = tuple(obj[key] for obj in (r, c) for key in ("fourth", "fourth_recovered"))
            else:
                advice = tuple(obj[key][b] for obj in (r, c) for key in ("reads", "recovered"))
            if not all(isinstance(a, list) and len(a) == 6 for a in advice):
                raise ValueError("Expected six reader entries per row")
            for j, entry in enumerate(zip(*advice, strict=True)):
                reads[:, i, b, j] = _reader(*entry, skipped=votes[i, j] < 0)
                read_ok[:, i, b, j] = [v is not None for v in entry[:2]]
    return _Bank(votes, drafts, reads, blind, read_ok, blind_ok, selected)


def _wave(a):
    """Sum work but use the longest serial chain in each parallel wave."""
    out = a.sum(axis=-2)
    out[..., LATENCY] = a[..., LATENCY].max(axis=-1)
    return out


def _placement(cube, ok):
    """Expected work of the review stage for each triple, integrating over assignments.

    A valid writer's failed reader chain remains in the cube. Only a missing writer
    suppresses its column. Each reader's marginal slot distribution is uniform.
    """
    full = ok.all(axis=2)
    distributed = cube.sum(axis=2).mean(axis=2)  # Each column has weight 1/3.
    # For iid placement, the two *other* draws must have valid writers too.
    independent = distributed * (ok.mean(axis=2, keepdims=True) ** 2)
    distributed *= full[..., None]
    dur = cube[..., LATENCY]
    independent_time = np.zeros_like(full, dtype=float)
    spread_time = np.zeros_like(independent_time)
    for i, j, k in INDEPENDENT:
        peak = np.maximum(np.maximum(dur[:, :, 0, i], dur[:, :, 1, j]), dur[:, :, 2, k])
        independent_time += (ok[..., i] & ok[..., j] & ok[..., k]) * peak
        if (i, j, k) in PERMUTATIONS:
            spread_time += peak
    distributed[..., LATENCY] = full * spread_time / 6
    independent[..., LATENCY] = independent_time / 27
    shared = _wave(cube.swapaxes(2, 3)).mean(axis=2)
    return distributed, shared, independent


def _additional_draws(extra, more):
    """The two additional draws for sample5 are concurrent. Stop5 is sequential."""
    fixed = (2 / 3) * extra.sum(axis=2)
    fixed[..., LATENCY] = (
        sum(
            np.maximum(extra[..., i, LATENCY], extra[..., j, LATENCY])
            for i, j in combinations(range(3), 2)
        )
        / 3
    )
    early = extra.mean(axis=2)
    # P(fourth=i, fifth=j) is 1/6 before the stop decision, for i != j.
    for i, j in permutations(range(3), 2):
        early += more[..., i, None] * extra[..., j, :] / 6
    return _wave(extra), fixed, early


def _plans(bank, recovered, selected_panel=None):
    """Return input × starting triple × work for deployed policies."""
    ix = bank.selected if selected_panel is not None else slice(None)
    panel = PANELS[selected_panel or "base"]
    mode = int(recovered)
    w, d = bank.votes[ix], bank.drafts[ix]
    r = bank.reads[mode, ix][:, panel]
    b = bank.blind[mode, ix]
    ok = w[:, START] >= 0
    valid = ok.all(axis=2)
    totals = w[:, START].sum(axis=2)
    split = valid & (totals > 0) & (totals < 3)
    start = d[:, START]
    writer = _wave(start)
    one = start.mean(axis=2)
    order = w[:, REST]
    need5 = (order >= 0) & (order != (totals >= 2)[..., None])
    sixth, fifth, stop = _additional_draws(d[:, REST], need5)
    cube = r[:, :, START].swapaxes(1, 2)
    distributed, shared, independent = _placement(cube, ok)
    blind = _wave(b[:, panel])[:, None]
    expert = b[:, None, 3]

    def gate(leg):
        return writer + split[..., None] * leg

    plans = {
        "review": gate(distributed),
        "sample6": gate(sixth),
        "sample5": gate(fifth),
        "stop5": gate(stop),
        "writer3": writer,
        "fresh_panel": gate(blind),
        "one_expert": gate(expert),
        "always_review": writer + distributed,
        "always_shared": one + shared,
        "shared_valid": writer + valid[..., None] * shared,
        "iid": writer + independent,
        "iid_valid": writer + valid[..., None] * independent,
        "writer1": one,
        "expert_alone": expert,
        "panel_alone": blind,
    }
    for j, name in enumerate(READERS):
        plans[f"{name}_alone"] = b[:, None, j]
        plans[f"fresh_{name}"] = gate(b[:, None, j])
    for j in range(6):
        plans[f"slot{j + 1}"] = d[:, None, j]
    # Fully observed replacements require the deployed three readers and Phi alone.
    # A failed unaided call from an omitted reader is irrelevant to this subset.
    required_blind = bank.blind_ok[mode, ix][:, (*panel, 3)]
    return plans, valid, split, bank.read_ok[mode, ix][:, panel], required_blind, w


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def _random(values, rate):
    """Append the random policy. Both branches charge the entire initial triple."""
    base, always = values[..., KEY.index("writer3"), :], values[..., KEY.index("always_review"), :]
    matched = base + np.asarray(rate)[..., None] * (always - base)
    return np.concatenate([values, matched[..., None, :]], axis=-2)


def _fields(a):
    return np.concatenate(
        [
            a,
            a[..., [WORK.index("calls")]] - a[..., [WORK.index("requests")]],
            a[..., [WORK.index("input")]] + a[..., [WORK.index("output")]],
            a[..., [WORK.index("input")]] - a[..., [WORK.index("cached")]],
        ],
        axis=-1,
    )


def _cell(plan, first, *, bootstrap=True):
    """Retain weighted numerator and denominator separately until all strata are pooled."""
    policies, ok, fire, available, blind, votes = plan
    k, slots = (1, 3) if first else (20, 6)
    valid = ok[:, :k]
    split = fire[:, :k]
    complete = (votes[:, :slots] >= 0).all(1) & available[:, :, :slots].all((1, 2))
    full = complete & (votes >= 0).all(1) & blind.all(1)
    trigger = split.mean(1)
    admissible = valid.mean(1)
    rate = _ratio(trigger.mean(), admissible.mean())
    all_costs = np.stack([x[:, :k].mean(1) for x in policies.values()], axis=1)
    if tuple(policies)[: len(CONDITIONAL)] != CONDITIONAL:
        raise RuntimeError("Policy order changed")
    point = {
        "all": _random(all_costs.mean(0), rate),
        "trigger": trigger.mean(),
        "valid": admissible.mean(),
    }
    for name, mask in (
        ("split", split),
        ("valid_triples", valid),
        ("complete", complete[:, None]),
        ("fully_observed", full[:, None]),
    ):
        if mask.shape[1] == 1:
            values = (all_costs[:, : len(CONDITIONAL)] * mask[..., None]).mean(0)
        else:
            values = np.stack(
                [(policies[p][:, :k] * mask[..., None]).mean((0, 1)) for p in CONDITIONAL]
            )
        # A matched subset is a new sample. Conditional split costs, by contrast,
        # evaluate the original allocation at its full-sample rate.
        fitted = (
            _ratio((trigger * mask[:, 0]).sum(), (admissible * mask[:, 0]).sum())
            if name in ("complete", "fully_observed")
            else rate
        )
        point[name] = _random(values, fitted)
        point[name + "_mass"] = mask.mean()
    if not bootstrap:
        return point
    interval_cost = _fields(all_costs[:, : len(KEY)])[..., [POINT.index(k) for k in INTERVALS]]
    basis = np.column_stack([trigger, admissible, interval_cost.reshape(len(trigger), -1)])
    return point, basis


def _work_json(names, x):
    values = _fields(x)
    report = {}
    for name, row in zip(names, values, strict=True):
        stats = dict(zip(POINT, row.tolist(), strict=True))
        stats["cache_fraction"] = stats["cached"] / stats["input"] if stats["input"] else None
        report[name] = stats
    return report


def _point_json(point, names):
    out = {
        "policies": _work_json((*names, "random"), point["all"]),
        "trigger": float(point["trigger"]),
        "valid": float(point["valid"]),
        "matched_rate": float(_ratio(point["trigger"], point["valid"])),
        "conditional": {},
    }
    for key in ("split", "valid_triples", "complete", "fully_observed"):
        exposure = float(point[key + "_mass"])
        out["conditional"][key] = {
            "mass": exposure,
            "policies": _work_json((*CONDITIONAL, "random"), point[key] / exposure)
            if exposure
            else None,
        }
    return out


def _interval(x, policies):
    """First row is the original estimate, followed by paired bootstrap draws."""
    lo, hi = np.percentile(x[1:], [2.5, 97.5], axis=0)
    stats = np.stack((x[0], lo, hi), axis=-1).tolist()
    return {
        policy: dict(zip(INTERVALS, row, strict=True))
        for policy, row in zip(policies, stats, strict=True)
    }


def _draws(basis, rng, reps):
    """Group × writer × mode × statistic. Source order and RNG match six_draw."""
    n, writers, modes, width = basis.shape
    flat = basis.reshape(n, -1)
    samples = np.empty((reps + 1, flat.shape[1]))
    samples[0] = flat.mean(0)
    for begin in range(0, reps, 250):
        size = min(250, reps - begin)
        freq = rng.multinomial(n, np.full(n, 1 / n), size=size)
        samples[begin + 1 : begin + 1 + size] = freq @ flat / n
    means = samples.reshape(reps + 1, writers, modes, width)
    rate = _ratio(means[..., 0], means[..., 1])
    work = means[..., 2:].reshape(*rate.shape, len(KEY), len(INTERVALS))
    return _random(work, rate)


def _mean(points):
    return {k: np.mean([v[k] for v in points], axis=0) for k in points[0]}


def _describe(cells, samples, names):
    out = {}
    policies = (*KEY, "random")
    for i, key in enumerate(MODES):
        mode = _point_json(cells[key], names)
        draws = samples[:, i]
        mode["absolute"] = _interval(draws, policies)
        mode["review_minus"] = _interval(draws[:, :1] - draws[:, 1:], policies[1:])
        if i >= 2:
            mode["recovered_minus_natural"] = _interval(draws - samples[:, i - 2], policies)
        out[key] = mode
    for panel in PANELS:
        for mode in ("all20", "recovered"):
            k = (panel, mode)
            if k in cells:
                out.setdefault("panels", {}).setdefault(panel, {})[mode] = _point_json(
                    cells[k], names
                )
    return out


def _report(points, sampled, names):
    writers = {m: _describe(points[j], sampled[:, j], names) for j, m in enumerate(WRITERS)}
    pooled = {k: _mean([p[k] for p in points]) for k in points[0]}
    writers["equal_writers"] = _describe(pooled, sampled.mean(axis=1), names)
    return writers


def _index(rows):
    by = defaultdict(dict)
    groups, ids, selected = {}, {}, {}
    for r in rows:
        c, g, i, m = (r[k] for k in ("corpus", "group", "id", "writer"))
        if not all(isinstance(k, str) and k.strip() for k in (c, g, i, m)):
            raise ValueError("Invalid identifier")
        if c not in (*PUBLISHED, "stints") or m not in WRITERS:
            raise ValueError("Unknown study stratum")
        if groups.setdefault(g, c) != c:
            raise ValueError("Group shared across corpora")
        fourth = r["fourth"] is not None
        if selected.setdefault(g, fourth) != fourth:
            raise ValueError("Fourth-reader selection must be constant within group")
        signature = (g,) + tuple(
            obj[k]
            for obj in (r, r["cost"])
            for k in ("blind", "solo", "blind_recovered", "solo_recovered")
        )
        if ids.setdefault(i, signature) != signature:
            raise ValueError("Inconsistent pairing or reused unaided chain")
        if i in by[c, m]:
            raise ValueError("Duplicate input within writer")
        by[c, m][i] = r
    if not by:
        raise ValueError("Empty study")
    for c in sorted(set(groups.values())):
        if set(by[c, "qwen"]) != set(by[c, "olmo"]):
            raise ValueError("Both writers must cover identical inputs")
        ordered = sorted(by[c, "qwen"], key=lambda i: (ids[i][0], i))
        counts = defaultdict(int)
        for i in ordered:
            counts[ids[i][0]] += 1
        if len(counts) < 2 or set(counts.values()) != {3 if c == "stints" else 1}:
            raise ValueError("Expected at least two whole groups of the specified size")
        yield (
            c,
            len(counts),
            sum(selected[g] for g in counts),
            [[by[c, m][i] for i in ordered] for m in WRITERS],
        )


def _writer(rows, groups):
    bank = _bank(rows)
    points, basis = {}, []
    for recovered in (False, True):
        plan = _plans(bank, recovered)
        names = tuple(plan[0])
        for first in (False, True):
            key = MODES[2 * int(recovered) + int(first)]
            points[key], columns = _cell(plan, first)
            basis.append(columns.reshape(groups, -1, columns.shape[1]).mean(1))
        del plan
        if bank.selected.any():
            for panel in PANELS:
                plan = _plans(bank, recovered, selected_panel=panel)
                points[panel, MODES[2 * int(recovered)]] = _cell(plan, False, bootstrap=False)
                del plan
    return points, np.stack(basis, axis=1), names


def run(rows, reps=10000, seed=730109):
    """Return JSON-safe aggregate costs. Validate the locked roster separately before use."""
    if type(reps) is not int or reps < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Expected a positive draw count and a nonnegative integer seed")
    rng = np.random.default_rng(seed)
    out = {
        "reps": reps,
        "seed": seed,
        "interval_key": "[estimate, lower, upper] in native units, 95% pointwise paired percentile",
        "by_task": {},
        "macro": {},
    }
    macros = {"five_task": PUBLISHED, "original_pair": ORIGINAL, "new_three": NEW}
    accum = {}
    try:
        for c, n, selected, pairs in _index(rows):
            data = [_writer(r, n) for r in pairs]
            points = [x[0] for x in data]
            names = data[0][2]
            sampled = _draws(np.stack([x[1] for x in data], axis=1), rng, reps)
            out["by_task"][c] = {
                "groups": n,
                "inputs": len(pairs[0]),
                "fourth_groups": selected,
                "writers": _report(points, sampled, names),
            }
            for key, members in macros.items():
                if c not in members:
                    continue
                if key not in accum:
                    accum[key] = ([], np.zeros_like(sampled))
                parts, total = accum[key]
                parts.append(points)
                total += sampled
            del sampled
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed joined cost bank") from exc
    for key, (parts, total) in accum.items():
        if len(parts) == len(macros[key]):
            cells = [
                {
                    k: _mean([p[j][k] for p in parts])
                    for k in parts[0][j]
                    if all(k in p[j] for p in parts)
                }
                for j in range(2)
            ]
            out["macro"][key] = _report(cells, total / len(parts), names)
    if "five_task" not in out["macro"]:
        out["notice"] = "Missing published tasks. No five-task estimate reported."
    return out


# Independent path recount. Keep it separate from the vectorized estimators above.
_AUDIT_FIELDS = (
    "requests",
    "calls",
    "input",
    "output",
    "cached",
    "seconds",
    "latency",
    "usd",
    "recovery_calls",
)


def _charge(ledger, chains, times=6):
    """Six integer units per triple. Pay one unit for each equiprobable order."""
    elapsed = 0.0
    for c, natural in chains:
        ledger[0] += times
        ledger[1] += times * c["calls"]
        ledger[2] += times * c["input"]
        ledger[3] += times * c["output"]
        ledger[4] += times * c["cached"]
        ledger[5] += times * c["seconds"]
        elapsed = max(elapsed, c["seconds"])
        ledger[7] += times * c["usd"]
        ledger[8] += times * (c["calls"] - natural["calls"])
    ledger[6] += times * elapsed


def _recount(rows, first, recovered):
    legs = {
        p: [0] * len(_AUDIT_FIELDS)
        for p in (
            "writer3",
            "review",
            "unanimous",
            "sample6",
            "sample5",
            "stop5",
            "fresh_panel",
            "one_expert",
        )
    }
    starts = valid = trigger = 0
    for r in rows:
        w, c = r["drafts"], r["cost"]
        suffix = "_recovered" if recovered else ""
        draft = [(item, item) for item in c["drafts"]]
        blind = list(zip(c["blind" + suffix], c["blind"], strict=True))
        solo = [(c["solo" + suffix], c["solo"])]
        readers = c["recovered" if recovered else "reads"]
        for positions in combinations(range(3 if first else 6), 3):
            starts += 1
            _charge(legs["writer3"], [draft[j] for j in positions])
            votes = [w[j] for j in positions]
            if None in votes:
                continue
            valid += 1
            split = len(set(votes)) == 2
            branch = legs["review" if split else "unanimous"]
            for chosen in permutations(positions):
                path = [(readers[i][j], c["reads"][i][j]) for i, j in enumerate(chosen)]
                _charge(branch, path, times=1)
            if not split:
                continue
            trigger += 1
            _charge(legs["fresh_panel"], blind)
            _charge(legs["one_expert"], solo)
            rest = [j for j in range(6) if j not in positions]
            _charge(legs["sample6"], [draft[j] for j in rest])
            for a, b, _ in permutations(rest):
                _charge(legs["sample5"], [draft[a], draft[b]], times=1)
                _charge(legs["stop5"], [draft[a]], times=1)
                four = [*votes, w[a]]
                if None not in four and four.count(1) == 2:
                    _charge(legs["stop5"], [draft[b]], times=1)
    legs["always_review"] = [
        a + b for a, b in zip(legs["review"], legs.pop("unanimous"), strict=True)
    ]
    legs["random"] = [x * trigger / valid if valid else 0 for x in legs["always_review"]]
    for name, work in legs.items():
        if name != "writer3":
            for j, base in enumerate(legs["writer3"]):
                work[j] += base
    return {
        name: {k: v / (6 * starts) for k, v in zip(_AUDIT_FIELDS, work, strict=True)}
        for name, work in legs.items()
    }


def audit(rows, report):
    """Check every writer × corpus operational point against an independent scalar ledger."""
    by = defaultdict(list)
    for r in rows:
        by[r["corpus"], r["writer"]].append(r)
    if not by or set(by) != {(c, m) for c in report["by_task"] for m in ("qwen", "olmo")}:
        raise ValueError("Mismatched strata in cost recount")
    checked = 0
    worst = 0.0
    for (corpus, writer), values in by.items():
        estimates = report["by_task"][corpus]["writers"][writer]
        for mode in ("all20", "first3", "recovered", "first3_recovered"):
            points = _recount(values, mode.startswith("first3"), mode.endswith("recovered"))
            for name, row in points.items():
                for k, value in row.items():
                    observed = estimates[mode]["policies"][name][k]
                    error = abs(value - observed)
                    if not isfinite(error) or error > 1e-10 + 1e-9 * abs(value):
                        raise ArithmeticError(
                            f"Cost recount failed for {corpus}/{writer}/{mode}/{name}/{k}"
                        )
                    worst = max(worst, error)
                    checked += 1
    return {"rows": sum(map(len, by.values())), "checked": checked, "max_absolute_error": worst}
