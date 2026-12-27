"""Independent local recount for sealed, joined banks or fabricated examples.

Use raw YES/NO votes. Integrate the assignments in integers before converting
to probabilities. No training, model calls, key joins or prediction file
discovery. The supplied scorer is imported only to compare its returned values.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

PUBLIC = ("boolq", "ruletaker", "scitail", "semtab", "tabfact")
WRITERS = ("qwen", "olmo")
READERS = ("llama", "gemma", "mistral")
PANEL_POLICIES = {
    "review",
    "sample6",
    "writer3",
    "always_review",
    "always_shared",
    "shared_valid",
    "fresh_panel",
    "panel_alone",
    "random",
}
PANEL_RATES = {
    "trigger",
    "valid",
    "complete",
    "review_split",
    "sample_split",
    "writer_split",
    "conditional_rate",
}
EXTRA_KEYS = {"recovered", "blind_recovered", "solo_recovered", "fourth", "fourth_recovered"}
CORRECT, WRONG, DEFER, TIE = range(4)
SLOTS = range(6)
STARTS = tuple(
    (t, tuple(permutations(t)), tuple(permutations(i for i in SLOTS if i not in t)))
    for t in combinations(SLOTS, 3)
)
SEED = 730109


def _binary(x):
    return type(x) is int and x in (0, 1)


def _votes(x, n):
    return isinstance(x, (tuple, list)) and len(x) == n and all(v is None or _binary(v) for v in x)


def _validate(row):
    if not {"drafts", "label", "reads", "blind", "solo"} <= row.keys():
        raise ValueError("Incomplete bank")
    if EXTRA_KEYS.intersection(row) and not EXTRA_KEYS.issubset(row):
        raise ValueError("Partial recovery schema")
    if not _binary(row["label"]) or not _votes(row["drafts"], 6):
        raise ValueError("Invalid reference or writer votes")
    for recovered in (False, True):
        if recovered and "recovered" not in row:
            continue
        reads = row["recovered" if recovered else "reads"]
        suffix = "_recovered" if recovered else ""
        blind, solo = row["blind" + suffix], row["solo" + suffix]
        phi = row.get("fourth" + suffix)
        if not _votes(blind, 3) or (solo is not None and not _binary(solo)):
            raise ValueError("Invalid unaided votes")
        if not isinstance(reads, (tuple, list)) or len(reads) != 3:
            raise ValueError("Expected three reader rows")
        panels = [*reads] if phi is None else [*reads, phi]
        for votes in panels:
            if not _votes(votes, 6):
                raise ValueError("Invalid reader votes")
            if any(d is None and v is not None for d, v in zip(row["drafts"], votes, strict=True)):
                raise ValueError("Review without a draft")
        if recovered:
            if (row.get("fourth") is None) != (phi is None):
                raise ValueError("Inconsistent fourth-reader selection")
            original = [row["blind"], [row["solo"]], *row["reads"]]
            if phi is not None:
                original.append(row["fourth"])
            for before, after in zip(original, [blind, [solo], *panels], strict=True):
                if any(a is not None and a != b for a, b in zip(before, after, strict=True)):
                    raise ValueError("Recovery changed an observed decision")


def _vote(votes, label):
    if None in votes:
        return DEFER
    score = 2 * votes.count(label) - len(votes)
    if score == 0:
        return TIE
    return CORRECT if score > 0 else WRONG


def _mass(outcomes):
    n = 2 * len(outcomes)
    ties = outcomes.count(TIE)
    c = 2 * outcomes.count(CORRECT) + ties
    w = 2 * outcomes.count(WRONG) + ties
    if c + w + 2 * outcomes.count(DEFER) != n:
        raise ArithmeticError("Lost an assignment")
    return c / n, w / n, (n - c - w) / n


def _iid(reads, t, y):
    # For a with-replacement panel the three pairwise intersections count an
    # all-correct assignment three times. Remove two copies. Any missing vote
    # makes the assignment ineligible for a majority.
    a, b, c = [[v[j] for j in t] for v in reads]
    ca, cb, cc = a.count(y), b.count(y), c.count(y)
    va, vb, vc = 3 - a.count(None), 3 - b.count(None), 3 - c.count(None)
    correct = ca * cb * vc + ca * cc * vb + cb * cc * va - 2 * ca * cb * cc
    valid = va * vb * vc
    return [CORRECT] * correct + [WRONG] * (valid - correct) + [DEFER] * (27 - valid)


@dataclass
class Record:
    mass: dict
    rates: dict


def enumerate_row(row, *, first=False, recovered=False, replace=None):
    """One labelled bank, retaining all assignment, failure and fair tie mass.

    Set first to hold slots 1–3 fixed. In both modes each of the six orders for
    the spare draws receives equal weight. Replace is the name of a base reader
    to swap for the fourth reader on its preselected groups.
    """
    _validate(row)
    y, w = row["label"], row["drafts"]
    suffix = "_recovered" if recovered else ""
    reads = list(row["recovered" if recovered else "reads"])
    blind = list(row["blind" + suffix])
    if replace is not None:
        fourth = row["fourth" + suffix]
        if fourth is None:
            raise ValueError("Unselected replacement panel")
        reads[READERS.index(replace)] = fourth
        blind[READERS.index(replace)] = row["solo" + suffix]
    panel, expert = _vote(blind, y), _vote([row["solo" + suffix]], y)
    singles = [_vote([v], y) for v in blind]
    distributed = defaultdict(list)
    for k, v in enumerate(w):
        distributed[f"slot{k + 1}"].append(_vote([v], y))
    for name, v in zip(READERS, singles, strict=True):
        distributed[name + "_alone"].append(v)
    distributed["panel_alone"].append(panel)
    distributed["expert_alone"].append(expert)
    final = _vote(w, y)
    paired = int(None not in w)
    starts = STARTS[:1] if first else STARTS
    valid = trigger = calls = switches = reader_term = writer_term = 0
    review_hit = writer_hit = sample_hit = shadow_hit = 0
    for t, assignments, spares in starts:
        votes = [w[j] for j in t]
        base = _vote(votes, y)
        ok = base != DEFER
        split = ok and len(set(votes)) == 2
        valid += ok
        trigger += split
        routed = [_vote((reads[0][a], reads[1][b], reads[2][c]), y) for a, b, c in assignments]
        shared = [_vote([r[j] for r in reads], y) for j in t]
        iid = _iid(reads, t, y)
        distributed["writer3"].append(base)
        distributed["writer1"].extend(_vote([v], y) for v in votes)
        distributed["always_review"].extend(routed)
        distributed["always_shared"].extend(shared)
        distributed["shared_valid"].extend(shared if ok else [DEFER] * 3)
        distributed["iid"].extend(iid)
        distributed["iid_valid"].extend(iid if ok else [DEFER] * 27)
        distributed["review"].extend(routed if split else [base] * 6)
        distributed["fresh_panel"].append(panel if split else base)
        distributed["one_expert"].append(expert if split else base)
        for name, v in zip(READERS, singles, strict=True):
            distributed["fresh_" + name].append(v if split else base)
        distributed["sample6"].append(final if split else base)
        if split:
            review_hit += routed.count(CORRECT)
            writer_hit += base == CORRECT
            sample_hit += 2 * (final == CORRECT) + (final == TIE)
            for a, b, _ in spares:
                sample = votes + [w[a], w[b]]
                distributed["sample5"].append(_vote(sample, y))
                # Stop on failure or the third matching vote, whichever comes first.
                end = 4
                if w[a] is not None and sample[:4].count(1) == 2:
                    end += 1
                calls += end
                distributed["stop5"].append(_vote(sample[:end], y))
        else:
            calls += 18
            distributed["sample5"].extend([base] * 6)
            distributed["stop5"].extend([base] * 6)
        if paired:
            other = len({w[j] for j in spares[0]}) == 2
            switches += other != split
            reader_term += (split - other) * routed.count(CORRECT)
            writer_term += (other - split) * (base == CORRECT)
            shadow_hit += routed.count(CORRECT) if other else 6 * (base == CORRECT)
    mass = {p: _mass(v) for p, v in distributed.items()}
    n = len(starts)
    own = reader_term + 6 * writer_term
    if paired and own != distributed["review"].count(CORRECT) - shadow_hit:
        raise ArithmeticError("Invalid complementary-trigger decomposition")
    if paired and not first:
        if not mass["sample5"] == mass["sample6"] == mass["stop5"]:
            raise ArithmeticError("Sampling identity violated")
        six = distributed["sample6"]
        sampling_gain = 2 * (six.count(CORRECT) - distributed["writer3"].count(CORRECT))
        if sampling_gain + six.count(TIE) != 2 * writer_term:
            raise ArithmeticError("Complementary writer term disagrees with sampling gain")
        m = min(w.count(0), w.count(1))
        if switches != (0, 20, 8, 0)[m] or writer_term != (
            4 * (1 if w.count(y) == 4 else -1) if m == 2 else 0
        ):
            raise ArithmeticError("Complementary-trigger identity violated")
    observed = range(3 if first else 6)
    rates = {
        "valid": valid / n,
        "trigger": trigger / n,
        "stop5_calls": calls / (6 * n),
        "complete": float(all(r[j] is not None for r in reads for j in observed)),
        "paired": float(paired),
        "switch": switches / n,
        "writer_term": writer_term / n,
        "review_term": reader_term / (6 * n),
        "own_minus_other": own / (6 * n),
        "writer_split": writer_hit / n,
        "sample_split": sample_hit / (2 * n),
        "review_split": review_hit / (6 * n),
    }
    return Record(mass, rates)


def _pair(rows, roster):
    """Sort first by group, then by input, with both writers on the same axis."""
    items, groups, paired = {}, {}, {}
    selected = {}
    for r in rows:
        _validate(r)
        if not {"id", "group", "writer", "corpus"} <= r.keys():
            raise ValueError("Incomplete identifiers")
        if ("recovered" in rows[0]) != ("recovered" in r):
            raise ValueError("Inconsistent recovery schema")
        c, g, i, m = (r[k] for k in ("corpus", "group", "id", "writer"))
        if not all(isinstance(x, str) and x.strip() for x in (c, g, i, m)):
            raise ValueError("Bad identifier")
        if c not in (*PUBLIC, "stints") or m not in WRITERS:
            raise ValueError("Unexpected corpus or writer")
        if groups.setdefault(g, c) != c:
            raise ValueError("Group crosses corpora")
        if (i, m) in paired:
            raise ValueError("Duplicate writer and input")
        paired[i, m] = r
        identity = (
            c,
            g,
            r["label"],
            r["blind"],
            r["solo"],
            "recovered" in r,
            r.get("blind_recovered"),
            r.get("solo_recovered"),
        )
        if items.setdefault(i, identity) != identity:
            raise ValueError("Mismatched group, label or shared unaided decisions")
        has_phi = r.get("fourth") is not None
        if selected.setdefault(g, has_phi) != has_phi:
            raise ValueError("Fourth-reader selection varies within a group")
    if not paired or len(items) * 2 != len(paired):
        raise ValueError("Missing writer or empty input")
    if roster is not None:
        expected = [(r["id"], r["corpus"], r["group"]) for r in roster]
        if sorted(expected) != sorted((i, x[0], x[1]) for i, x in items.items()):
            raise ValueError("Joined inputs do not match the roster")
    by_task = defaultdict(list)
    for i, (c, g, *_) in items.items():
        by_task[c].append((g, i))
    result = {}
    for c, ids in sorted(by_task.items()):
        counts = Counter(g for g, _ in ids)
        if len(counts) < 2 or set(counts.values()) != {3 if c == "stints" else 1}:
            raise ValueError("Invalid source count or group size")
        keys = sorted(ids)
        result[c] = {m: [paired[i, m] for _, i in keys] for m in WRITERS}
    return result


class _Checks:
    """Keep a compact receipt, never a row trace or an identifier."""

    def __init__(self):
        self.totals = Counter()
        self.errors = defaultdict(float)

    def equal(self, target, name, observed, expected):
        if observed is None or expected is None:
            if observed is not expected:
                raise AssertionError(f"{target} {name} has a mismatched denominator")
            self.totals[target] += 1
            return
        a = np.asarray(observed, dtype=float)
        b = np.asarray(expected, dtype=float)
        if a.shape != b.shape:
            raise AssertionError(f"{target} shape mismatch in {name}")
        error = float(np.max(np.abs(a - b)))
        if not math.isfinite(error) or error > 1e-10:
            raise AssertionError(f"{target} disagreement in {name} (max error {error:.3g})")
        self.totals[target] += a.size
        self.errors[target] = max(self.errors[target], error)


def _components(split, links):
    """Walk observed and omitted vertices before counting retained sources."""
    graph = defaultdict(set)
    for edge in links:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            raise ValueError("Invalid source link")
        a, b = edge
        if not all(isinstance(x, str) and x.strip() for x in (a, b)):
            raise ValueError("Invalid source identifier")
        graph[a].add(b)
        graph[b].add(a)
    seen, component = {}, {}
    for c, sub in split.items():
        indices = []
        next_id = 0
        for g in sorted({r["group"] for r in sub["qwen"]}):
            if g not in seen:
                pending = [g]
                while pending:
                    node = pending.pop()
                    if node not in seen:
                        seen[node] = (c, next_id)
                        pending.extend(graph[node])
                next_id += 1
            task, k = seen[g]
            if task != c:
                raise ValueError("Linked component crosses corpora")
            indices.append(k)
        component[c] = indices
    return component


def _resample(records, groups, rng=None, reps=0, components=None):
    """Exact integer units per row. Keep source weights when linking groups."""
    first = records["qwen"][0]
    names = tuple(first.mass)
    attrs = tuple(first.rates)
    columns = np.asarray(
        [
            [
                [x for p in names for x in r.mass[p]] + [r.rates[k] for k in attrs]
                for r in records[m]
            ]
            for m in WRITERS
        ]
    ).transpose(1, 0, 2)
    # LCM of 20*27 (independent routes), 20*6, 20*3, 20*2, 6 and 1.
    unit = 1080
    integer = np.rint(columns * unit)
    if np.max(np.abs(integer - columns * unit)) > 1e-9:
        raise ArithmeticError("Outcome has unaccounted fractional mass")
    n = len(integer)
    flat = integer.reshape(groups, n // groups, -1).sum(axis=1)
    flat = np.column_stack((flat, np.full(groups, n // groups)))
    if components is not None:
        groups = max(components) + 1
        pool = np.zeros((groups, flat.shape[1]))
        for k, row in zip(components, flat, strict=True):
            pool[k] += row
        flat = pool
    draws = np.empty((reps + 1, flat.shape[1]))
    draws[0] = flat.sum(axis=0)
    for start in range(1, reps + 1, 157):
        stop = min(start + 157, reps + 1)
        counts = rng.multinomial(groups, [1 / groups] * groups, size=stop - start)
        draws[start:stop] = counts @ flat
    # All count products and sums are exact integers at the proposed sample sizes.
    means = (draws[:, :-1] / (unit * draws[:, -1:])).reshape(reps + 1, 2, -1)
    rates = {k: means[:, :, i] for i, k in enumerate(attrs, start=3 * len(names))}
    mass = {k: means[:, :, 3 * j : 3 * (j + 1)] for j, k in enumerate(names)}
    valid = rates["valid"]
    rate = np.divide(rates["trigger"], valid, out=np.zeros_like(valid), where=valid > 0)
    mass["random"] = mass["writer3"] + rate[:, :, None] * (mass["always_review"] - mass["writer3"])
    rates["conditional_rate"] = rate
    return mass, rates


def _interval(series):
    """Hand interpolation on the sorted replicate vector, in percentage points."""
    ordered = sorted(series[1:])

    def quantile(numerator):
        low, rem = divmod((len(ordered) - 1) * numerator, 40)
        a = ordered[low]
        return a if rem == 0 else a + (ordered[low + 1] - a) * rem / 40

    return [float(100 * v) for v in (series[0], quantile(1), quantile(39))]


def _check_reference(check, block, sub, records, report, mass, rates):
    for j, m in enumerate(WRITERS):
        raw, attrs = block(sub[m])
        writer = report["writers"][m]
        for k, values in raw.items():
            check.equal("reference_row", k, values, [r.mass[k] for r in records[m]])
        for k, values in attrs.items():
            check.equal("reference_row", k, values, [r.rates[k] for r in records[m]])
        for k, values in writer["correct_wrong_defer"].items():
            check.equal("reference_mean", k, values, mass[k][0, j])
        for k, values in writer["rates"].items():
            check.equal("reference_mean", k, values, rates[k][0, j])
        check.equal(
            "reference_mean",
            "conditional_rate",
            writer["conditional_rate"],
            rates["conditional_rate"][0, j],
        )
        check.equal(
            "reference_mean",
            "nominal calls",
            writer["nominal_review_or_sample6_calls"],
            3 + 3 * rates["trigger"][0, j],
        )
        for name, key, suffix in (
            (("writer_term", "review_term", "own_minus_other", "switch"), "paired", "_valid6"),
            (("writer_split", "review_split", "sample_split"), "trigger", "_conditional"),
        ):
            denominator = rates[key][0, j]
            for k in name:
                expected = rates[k][0, j] / denominator if denominator else None
                check.equal("reference_mean", k, writer[k + suffix], expected)
    effects = {}
    for k, pair in report["both_writers_review_minus_pp"].items():
        effect = (mass["review"] - mass[k])[:, :, CORRECT]
        effects[k] = effect
        check.equal("reference_interval_pp", k, pair, _interval(effect.mean(axis=1)))
        for j, m in enumerate(WRITERS):
            item = report["writers"][m]["review_minus_pp"][k]
            check.equal("reference_interval_pp", k, item, _interval(effect[:, j]))
    return effects


def _check_production(check, writers, mode, mass, rates, panel=None):
    """Check absolute masses, changes, routing rates and paired all20 intervals."""
    for j, m in enumerate(WRITERS):
        out = writers[m][panel][mode] if panel else writers[m][mode]
        for k, values in mass.items():
            if panel and k not in PANEL_POLICIES:
                continue
            for key, data in (("policies", values), ("review_minus", mass["review"] - values)):
                if key == "review_minus" and k == "review":
                    continue
                stats = out[key][k]
                for i, name in enumerate(("correct", "wrong", "defer")):
                    what = f"{m}/{mode}/{key}/{k}/{name}"
                    if len(data) > 1 and key == "review_minus":
                        check.equal(
                            "production_interval_pp", what, stats[name], _interval(data[:, j, i])
                        )
                    else:
                        check.equal(
                            "production_point_pct", what, stats[name][0], 100 * data[0, j, i]
                        )
                if key == "policies":
                    c, w, _ = data[0, j]
                    check.equal(
                        "production_point_pct", k + " coverage", stats["coverage"][0], 100 * (c + w)
                    )
                    check.equal(
                        "production_point_pct",
                        k + " accuracy",
                        stats["conditional_accuracy"][0],
                        100 * c / (c + w) if c + w > 0 else None,
                    )
        for k, values in rates.items():
            if not panel or k in PANEL_RATES:
                scale = 1 if k == "stop5_calls" else 100
                check.equal(
                    "production_point", f"{m}/{mode}/{k}", out["rates"][k][0], scale * values[0, j]
                )
        if not panel:
            pair = rates["paired"][0, j]
            for key in ("writer_term", "review_term", "own_minus_other", "switch"):
                check.equal(
                    "production_point_pct",
                    key,
                    out["complement"][key][0],
                    100 * rates[key][0, j] / pair if pair else None,
                )
            change = rates["review_split"][0, j] - rates["sample_split"][0, j]
            trigger = rates["trigger"][0, j]
            check.equal(
                "production_point_pct",
                "review_minus_sample",
                out["split_conditional"]["review_minus_sample"][0],
                100 * change / trigger if trigger else None,
            )


def _extra_modes(check, sub, writers, groups):
    modes = ["first3"]
    if "recovered" in sub["qwen"][0]:
        modes += ["recovered", "first3_recovered"]
    for mode in modes:
        records = {
            m: [
                enumerate_row(
                    r, first=mode.startswith("first3"), recovered=mode.endswith("recovered")
                )
                for r in sub[m]
            ]
            for m in WRITERS
        }
        _check_production(check, writers, mode, *_resample(records, groups))
    subset = {m: [r for r in sub[m] if r.get("fourth") is not None] for m in WRITERS}
    if subset["qwen"]:
        panel_groups = len({r["group"] for r in subset["qwen"]})
        for name in ("panels", "panels_recovered"):
            for replacement in (None, *READERS):
                p = "base" if replacement is None else "replace_" + replacement
                records = {
                    m: [
                        enumerate_row(r, recovered=name == "panels_recovered", replace=replacement)
                        for r in subset[m]
                    ]
                    for m in WRITERS
                }
                _check_production(check, writers, p, *_resample(records, panel_groups), panel=name)


def _check_starts(check, writers, records, groups):
    for m in (*WRITERS, "equal_writers"):
        models = WRITERS if m == "equal_writers" else (m,)
        cases = [r for name in models for r in records[name]]
        trigger = np.array([round(20 * r.rates["trigger"]) for r in cases])
        valid = sum(round(20 * r.rates["valid"]) for r in cases)
        issued = sum(round(120 * (1 - r.mass["review"][DEFER])) for r in cases)
        expected = {
            "sources_any_split": trigger.reshape(len(models), groups, -1).any(axis=(0, 2)).sum(),
            "valid_starts": valid,
            "split_starts": trigger.sum(),
            "split_assignments": 6 * trigger.sum(),
            "deferred_split_assignments": 6 * valid - issued,
            "complete_grids": sum(r.rates["complete"] for r in cases),
        }
        for k, v in expected.items():
            check.equal("production_point", k, writers[m]["all20"]["counts"][k], v)


def _check_linked(check, writers, delta):
    for j, m in enumerate((*WRITERS, "equal_writers")):
        expected = _interval(delta[:, j] if j < 2 else delta.mean(axis=1))
        observed = writers[m]["linked"]["review_minus"]["sample6"]["correct"]
        check.equal("production_interval_pp", "linked/" + m, observed, expected)


def audit(rows, production=None, reps=10000, seed=SEED, *, roster=None, links=None):
    """Return aggregate checks only. With production, pass the result of analysis.run."""
    from .reference import six_draw

    if type(reps) is not int or reps < 1:
        raise ValueError("Need a positive number of paired resamples")
    rows = list(rows)
    split = _pair(rows, roster)
    clusters = _components(split, links) if links is not None else {}
    changed = any(len(q) != len(set(q)) for q in clusters.values())
    link_rng = np.random.Generator(np.random.PCG64(seed))
    linked = []
    expected = six_draw.run(rows, reps=reps, seed=seed)
    rng = np.random.Generator(np.random.PCG64(seed))
    check = _Checks()
    effects = defaultdict(list)
    group_count = 0
    if production is not None:
        if set(production["by_task"]) != set(split):
            raise AssertionError("Production corpus mismatch")
        if production["seed"] != seed or production["reps"] != reps:
            raise AssertionError("Production resampling metadata mismatch")
        if production["extended_schema"] != ("recovered" in rows[0]):
            raise AssertionError("Production schema mismatch")
    for c, sub in split.items():
        records = {m: [enumerate_row(r) for r in sub[m]] for m in WRITERS}
        groups = len({r["group"] for r in sub["qwen"]})
        group_count += groups
        mass, rates = _resample(records, groups, rng, reps)
        ref = expected["by_task"][c]
        check.equal("reference_mean", "groups", ref["groups"], groups)
        diff = _check_reference(check, six_draw.block, sub, records, ref, mass, rates)
        if c in PUBLIC:
            for k, v in diff.items():
                effects[k].append(v)
        if changed:
            joined, _ = _resample(records, groups, link_rng, reps, clusters[c])
            delta = (joined["review"] - joined["sample6"])[:, :, CORRECT]
            if c in PUBLIC:
                linked.append(delta)
        if production is not None:
            actual = production["by_task"][c]
            check.equal("production_point", "groups", actual["groups"], groups)
            check.equal("production_point", "inputs", actual["inputs"], len(sub["qwen"]))
            selected = {r["group"] for r in sub["qwen"] if r.get("fourth") is not None}
            if c in clusters:
                check.equal(
                    "production_point",
                    "components",
                    actual["linked_components"],
                    len(set(clusters[c])),
                )
            if changed:
                _check_linked(check, actual["writers"], delta)
            _check_starts(check, actual["writers"], records, groups)
            check.equal(
                "production_point", "selected groups", actual["panel_groups"], len(selected)
            )
            check.equal(
                "production_interval_pp",
                "paired writers",
                actual["writers"]["equal_writers"]["all20"]["review_minus"]["sample6"]["correct"],
                _interval(diff["sample6"].mean(axis=1)),
            )
            _check_production(check, actual["writers"], "all20", mass, rates)
            _extra_modes(check, sub, actual["writers"], groups)
    primary = None
    if set(PUBLIC).issubset(split):
        if changed and production is not None:
            _check_linked(check, production["suites"]["five_task"], sum(linked) / len(PUBLIC))
        for k, tasks in effects.items():
            dual = sum(tasks) / len(PUBLIC)
            for j, m in enumerate((*WRITERS, "equal_writers")):
                result = _interval(dual[:, j] if j < 2 else dual.mean(axis=1))
                ref = expected["five_task_review_minus_pp"][k][m]
                check.equal("reference_interval_pp", k, ref, result)
                if k == "sample6" and m == "equal_writers":
                    primary = result
                if production is not None:
                    actual = production["suites"]["five_task"][m]["all20"]["review_minus"]
                    check.equal("production_interval_pp", k, actual[k]["correct"], result)
                    if k == "sample6":
                        check.equal(
                            "production_interval_pp",
                            m,
                            production["primary"]["review_minus_sample6_pp"][m],
                            result,
                        )
    elif "five_task_review_minus_pp" in expected or (
        production is not None and ("primary" in production or "five_task" in production["suites"])
    ):
        raise AssertionError("Incomplete public suite yielded a five-task estimate")
    return {
        "reps": reps,
        "seed": seed,
        "groups": group_count,
        "writer_inputs": len(rows),
        "locked_roster_checked": roster is not None,
        "source_links_checked": links is not None and production is not None,
        "production_checked": production is not None,
        "comparisons": dict(check.totals),
        "maximum_absolute_difference": dict(check.errors),
        "five_task_review_minus_sample6_pp": primary,
    }


def _read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joined", type=Path)
    parser.add_argument("--production", type=Path)
    parser.add_argument("--roster", type=Path, help="One JSONL row per locked id, group, corpus")
    parser.add_argument("--links", type=Path, help="JSON array of source group pairs")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    score = json.loads(args.production.read_text(encoding="utf-8")) if args.production else None
    roster = _read(args.roster) if args.roster else None
    links = json.loads(args.links.read_text(encoding="utf-8")) if args.links else None
    report = audit(_read(args.joined), score, args.reps, args.seed, roster=roster, links=links)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
