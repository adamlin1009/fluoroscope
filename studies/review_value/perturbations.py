"""Post-seal supplement. Compare two instruction-order signals at fixed review volume."""

from collections import defaultdict

import numpy as np

from .evaluation.bank import COLUMNS, LAT, USD, mass, panel, stage
from .evaluation.ranking import Rank, source_draws
from .evaluation.schema import CPU_PRICE, LEAVES, NEW, OLD, SEED, WRITERS, _leaf, number

PROBES = ("flip", "dissent")
LEARNED = ("risk", "value")
BASELINES = ("never", "random", "disagreement", *LEARNED)
COMPARISONS = [(a, b) for a in PROBES for b in BASELINES] + [("flip", "dissent")]
RATE = 10


def _pairs(rows):
    items = defaultdict(dict)
    strata = {}
    for r in rows:
        identifier, group, task, writer = (r[key] for key in ("id", "group", "corpus", "writer"))
        family = r["family"] if task == "stints" else ""
        if task not in (*NEW, *OLD, "stints") or writer not in WRITERS:
            raise ValueError("Unknown corpus or writer")
        if any(not isinstance(x, str) or not x.strip() for x in (identifier, group)):
            raise ValueError("Invalid item or group")
        if task == "stints" and (not isinstance(family, str) or not family.strip()):
            raise ValueError("Missing family")
        if strata.setdefault(group, (task, family)) != (task, family):
            raise ValueError("Source spans strata")
        if type(r["label"]) is not int or r["label"] not in (0, 1):
            raise ValueError("Invalid reference bit")
        if writer in items[identifier]:
            raise ValueError("Duplicate writer on item")
        items[identifier][writer] = r

    if not items:
        raise ValueError("Empty cohort")
    result = defaultdict(list)
    for pair in items.values():
        if set(pair) != set(WRITERS):
            raise ValueError("Missing paired writer")
        a, b = (pair[w] for w in WRITERS)
        if (a["label"], a["group"]) != (b["label"], b["group"]):
            raise ValueError("Inconsistent reference or source")
        result[a["corpus"]].append(pair)
    for entries in result.values():
        entries.sort(key=lambda p: (p["olmo"]["group"], p["olmo"]["id"]))
    return result


def _read(rows, key, shape):
    """Read only the requested prefix, including the cost of every required failure."""
    bits = np.empty((len(rows), *shape), dtype=np.int8)
    cost = np.zeros((*bits.shape, len(COLUMNS)))
    for idx in np.ndindex(bits.shape):
        row = rows[idx[0]]
        vote, work = row[key], row["cost"][key]
        for j in idx[1:]:
            vote, work = vote[j], work[j]
        skip = key == "reads" and row["drafts"][idx[-1]] is None
        _leaf(vote, work, skip, None)
        bits[idx] = -1 if vote is None else vote
        cost[idx] = [*(work[k] for k in LEAVES), int(not skip), work["seconds"], 0, 0]
    return bits, cost


def _learned(rows, valid):
    scores = {name: np.zeros(len(rows)) for name in LEARNED}
    features = np.zeros((len(rows), len(COLUMNS)))
    for i, row in enumerate(rows):
        pred = row.get("pred")
        cpu = row.get("feature_s", 0 if not valid[i] else None)
        wall = row.get("feature_wall_s", cpu)
        if not number(cpu) or not number(wall):
            raise ValueError("Missing or invalid feature timing")
        if not valid[i]:
            if pred is not None or cpu or wall:
                raise ValueError("Invalid triple received learned features")
            continue
        for name in LEARNED:
            if not isinstance(pred, dict) or not number(pred.get(name), -int(name == "value"), 1):
                raise ValueError("Invalid learned score")
            scores[name][i] = pred[name]
        features[i, USD] = cpu * CPU_PRICE
        features[i, LAT] = wall
        features[i, -2:] = cpu, wall
    return scores, features


class _Bank:
    """No slot beyond index two is accessed. The probe never supplies a vote to a panel."""

    def __init__(self, rows):
        self.n = len(rows)
        self.groups = np.array([r["group"] for r in rows])
        t, draft_cost = _read(rows, "drafts", (3,))
        p, probe_cost = _read(rows, "perturbation", ())
        self.probe_work = probe_cost
        self.full = np.ones(self.n, dtype=bool)
        self.valid = (t >= 0).all(axis=1)
        self.observed = self.valid & (p >= 0)
        majority = (t.sum(axis=1) >= 2).astype(np.int8)
        self.unanimous = self.valid & (t.min(axis=1) == t.max(axis=1))
        split = self.valid & ~self.unanimous
        self.strata = {
            "unanimous": self.unanimous,
            "split_slot0_majority": split & (t[:, 0] == majority),
            "split_slot0_minority": split & (t[:, 0] != majority),
        }

        # A missing new verdict joins the low-priority tie. It remains missing
        # for every comparison of observed verdicts.
        self.scores, self.feature = _learned(rows, self.valid)
        self.scores.update(
            disagreement=split,
            flip=self.observed & (p != t[:, 0]),
            dissent=self.observed & (p != majority),
        )
        self.ranks = {
            (scope, name): Rank(self.scores[name], pool)
            for scope, pool in (("all", self.valid), ("unanimous", self.unanimous))
            for name in LEARNED
        }

        # Reference-dependent fields below have no role in the scores or eligibility.
        y = np.array([r["label"] for r in rows])
        rv, rc = _read(rows, "reads", (3, 3))
        self.base = mass(np.where(t < 0, -1, t == y[:, None]))
        self.work = stage(draft_cost)
        reviewed = panel(np.where(rv < 0, -1, rv == y[:, None, None]), rc)
        self.delta = reviewed.mass - self.base
        self.probe_increment = probe_cost.copy()
        self.probe_increment[:, LAT] = np.maximum(0, probe_cost[:, LAT] - self.work[:, LAT])
        good, self.error, _ = self.base.T
        c, w, d = reviewed.mass.T
        self.events = {
            "reviewed": np.ones(self.n),
            "detected": self.error,
            "corrected": self.error * c,
            "spoiled": good * w,
            "lost": good * d,
            "error_deferred": self.error * d,
            "unanimous_detected": self.unanimous * self.error,
            "missing_reviewed": p < 0,
            "missing_net": (p < 0) * self.delta[:, 0],
        }
        for name, mask in self.strata.items():
            self.events[name + "_reviewed"] = mask
            self.events[name + "_net"] = mask * self.delta[:, 0]
        self.effects = np.column_stack((self.delta, reviewed.work, *self.events.values()))

        self.paired = (t[:, 0] >= 0) & (p >= 0)
        self.missing_slot0 = t[:, 0] < 0
        self.missing = p < 0
        self.pair_signals = {
            "changed_pct": t[:, 0] != p,
            "to_correct_pct": (p == y) & (t[:, 0] != y),
            "to_wrong_pct": (p != y) & (t[:, 0] == y),
        }
        self.ordinary = (t[:, 1:] != t[:, :1]).mean(axis=1)


def _ratio(x, y):
    return np.divide(x, y, out=np.full_like(y, np.nan, dtype=float), where=y > 0)


def _diagnostics(bank, freq, out):
    f = freq / freq.sum(axis=1, keepdims=True)
    paired = f @ bank.paired
    observed = f @ bank.observed
    out["paired", "available_pct"] = 100 * paired
    out["paired", "missing_probe_pct"] = 100 * (f @ bank.missing)
    for name, x in bank.pair_signals.items():
        out["paired", name] = 100 * _ratio(f @ (bank.paired & x), paired)
    out["paired", "probe_minus_slot0_pp"] = (
        out["paired", "to_correct_pct"] - out["paired", "to_wrong_pct"]
    )
    for name in PROBES:
        out["paired", name + "_on_observed_valid_pct"] = 100 * _ratio(
            f @ bank.scores[name], observed
        )
    ordinary = 100 * _ratio(f @ (bank.observed * bank.ordinary), observed)
    out["paired", "ordinary_on_observed_valid_pct"] = ordinary
    out["paired", "flip_minus_ordinary_pp"] = out["paired", "flip_on_observed_valid_pct"] - ordinary
    for name, subset in bank.strata.items():
        for category, submask in (
            ("agrees", bank.observed & ~bank.scores["dissent"]),
            ("dissents", bank.scores["dissent"]),
            ("missing", bank.missing),
        ):
            subset_weight = f * (subset & submask)
            den = subset_weight.sum(axis=1)
            out["strata", name, category, "share_pct"] = 100 * den
            out["strata", name, category, "error_pct"] = 100 * _ratio(
                subset_weight @ bank.error, den
            )
            out["strata", name, category, "review_gain_pp"] = 100 * _ratio(
                subset_weight @ bank.delta[:, 0], den
            )
        for metric, diff in (("error_pct", "error_pp"), ("review_gain_pp", "review_gain_pp")):
            out["strata", name, "dissents_minus_agrees", diff] = (
                out["strata", name, "dissents", metric] - out["strata", name, "agrees", metric]
            )


def _binary_weights(counts, high):
    """Allocate integer hundredths of a case before dividing across a tied block."""
    n = counts.sum(axis=1)
    top = counts @ high
    budget = n * RATE
    a = np.minimum(1, budget / np.maximum(1, 100 * top))
    b = np.maximum(0, budget - 100 * top) / np.maximum(1, 100 * (n - top))
    return np.where(high, a[:, None], b[:, None])


def _selections(bank, scope, freq, f):
    eligible = f * bank.valid
    counts = freq * (bank.valid if scope == "all" else bank.unanimous)
    yield "never", np.zeros_like(eligible)
    yield "random", eligible * (RATE / 100)
    for name in ("disagreement", *PROBES):
        yield name, eligible * _binary_weights(counts, bank.scores[name])
    for name in LEARNED:
        bound = bank.ranks[scope, name].bind(freq, [RATE])
        yield name, eligible * bound.weights(0)


def _scope(bank, scope, freq, mask, out):
    den = freq @ mask
    f = freq * mask / np.where(den > 0, den, 1)[:, None]
    baseline = f @ bank.base
    origin = f @ bank.work
    probe = f @ bank.probe_increment
    cpu = f @ bank.feature
    any_reviews = (f @ bank.valid) * RATE / 100
    unanimous_errors = f @ bank.events["unanimous_detected"]
    for name, picks in _selections(bank, scope, freq, f):
        delta = picks @ bank.effects
        end = 3 + len(COLUMNS)
        result = baseline + delta[:, :3]
        extra = delta[:, 3:end].copy()
        if name in PROBES:
            extra += probe
        if name in LEARNED:
            extra += cpu
        total = origin + extra
        events = dict(zip(bank.events, delta[:, end:].T, strict=True))
        if not np.allclose(events["reviewed"], 0 if name == "never" else any_reviews, atol=1e-12):
            raise ValueError("Review quota failed")
        data = {
            "correct_pct": 100 * result[:, 0],
            "wrong_pct": 100 * result[:, 1],
            "defer_pct": 100 * result[:, 2],
            "gain_pp": 100 * delta[:, 0],
            "selected_writer_error_pct": 100 * _ratio(events["detected"], events["reviewed"]),
            "unanimous_error_recall_pct": 100
            * _ratio(events["unanimous_detected"], unanimous_errors),
            "additional_usd": extra[:, USD],
            "additional_calls": extra[:, 0],
            "tokens": total[:, 1] + total[:, 2],
            "retries": total[:, 0] - total[:, COLUMNS.index("nominal")],
            "net_per_1000_extra_calls": 1000 * _ratio(delta[:, 0], extra[:, 0]),
            **dict(zip(COLUMNS, total.T, strict=True)),
            **{
                event + ("_pp" if event.endswith("_net") else "_pct"): 100 * x
                for event, x in events.items()
            },
        }
        for metric, values in data.items():
            out[scope, "policy", name, metric] = np.where(den > 0, values, np.nan)

    def get(axis, metric):
        return out[scope, "policy", axis, metric]

    for a, b in COMPARISONS:
        contrast = a + "_minus_" + b
        for metric in (
            "gain_pp",
            "wrong_pct",
            "defer_pct",
            "detected_pct",
            "selected_writer_error_pct",
            "unanimous_error_recall_pct",
            "corrected_pct",
            "spoiled_pct",
            "lost_pct",
            "unanimous_net_pp",
            "split_slot0_majority_net_pp",
            "split_slot0_minority_net_pp",
            "missing_net_pp",
            "calls",
            "tokens",
            "usd",
            "latency",
        ):
            key = metric.removesuffix("_pct") + "_pp" if metric.endswith("_pct") else metric
            out[scope, "contrast", contrast, key] = get(a, metric) - get(b, metric)
        if b != "never":
            ca, cb = (get(axis, "additional_usd") for axis in (a, b))
            budget = np.minimum(ca, cb)
            gain = get(a, "gain_pp") * _ratio(budget, ca) - get(b, "gain_pp") * _ratio(budget, cb)
            out[scope, "contrast", contrast, "matched_gain_pp"] = gain
            out[scope, "contrast", contrast, "matched_additional_usd"] = budget


def _draws(bank, freq):
    output = {}
    for start in range(0, len(freq), 192):
        part = freq[start : start + 192].astype(float)
        block = {}
        _diagnostics(bank, part, block)
        _scope(bank, "all", part, bank.full, block)
        _scope(bank, "unanimous", part, bank.unanimous, block)
        for k, arr in block.items():
            if not start:
                output[k] = np.empty(len(freq))
            output[k][start : start + len(part)] = arr
    return output


def _summarize(series):
    result, missing = {}, {}
    for path, x in series.items():
        branch = result
        for part in path[:-1]:
            branch = branch.setdefault(part, {})
        absent = int((~np.isfinite(x[1:])).sum())
        if not np.isfinite(x[0]):
            entry = None
        elif absent:
            entry = [float(x[0]), None, None]
            missing["/".join(path)] = absent
        else:
            entry = [float(x[0]), *np.quantile(x[1:], [0.025, 0.975], method="linear").tolist()]
        branch[path[-1]] = entry
    result["undefined_draws"] = missing
    return result


def _counts(bank):
    cells = {}
    for name, mask in bank.strata.items():
        cells[name] = {}
        for category, present in (
            ("agrees", bank.observed & ~bank.scores["dissent"]),
            ("dissents", bank.scores["dissent"]),
            ("missing", bank.missing),
        ):
            here = mask & present
            cells[name][category] = {
                "n": int(here.sum()),
                "sources": int(len(set(bank.groups[here]))),
                "writer_errors": int(here @ bank.error),
                "positive_sources": int(len(set(bank.groups[here & (bank.delta[:, 0] > 0)]))),
                "negative_sources": int(len(set(bank.groups[here & (bank.delta[:, 0] < 0)]))),
            }
    return {
        "inputs": bank.n,
        "groups": len(set(bank.groups)),
        "valid": int(bank.valid.sum()),
        "unanimous": int(bank.unanimous.sum()),
        "paired": int(bank.paired.sum()),
        "missing_probe": int(bank.missing.sum()),
        "missing_slot0": int(bank.missing_slot0.sum()),
        "missing_both": int((bank.missing_slot0 & bank.missing).sum()),
        "missing_on_valid": int((bank.valid & bank.missing).sum()),
        "observed_valid": int(bank.observed.sum()),
        "flip": int(bank.scores["flip"].sum()),
        "dissent": int(bank.scores["dissent"].sum()),
        "strata": cells,
    }


def _support(bank, scope, mask):
    """Count actual sources moving each paired routing contrast, including fractional ties."""
    if not mask.any():
        return None
    frequency = np.ones((1, bank.n))
    f = mask[None, :] / mask.sum()
    selection = dict(_selections(bank, scope, frequency, f))
    _, ix = np.unique(bank.groups, return_inverse=True)
    result = {}
    for a, b in COMPARISONS:
        delta = (selection[a] - selection[b])[0]
        signed = np.bincount(ix.reshape(-1), weights=delta * bank.delta[:, 0])
        # Remove machine epsilon from mathematically identical routing probabilities.
        signed[np.abs(signed) < 1e-14] = 0
        absolute = np.abs(signed)
        result[a + "_minus_" + b] = {
            "different_route_weights": int((np.abs(delta) > 1e-14).sum()),
            "positive_groups": int((signed > 0).sum()),
            "negative_groups": int((signed < 0).sum()),
            "gross_positive_pp": float(100 * signed[signed > 0].sum()),
            "gross_negative_pp": float(100 * signed[signed < 0].sum()),
            "largest_abs_group_share": (
                float(absolute.max() / absolute.sum()) if absolute.sum() else None
            ),
        }
    return result


def _bill(work):
    report = dict(zip(LEAVES, work[: len(LEAVES)].tolist(), strict=True))
    report["nominal"] = int(work[COLUMNS.index("nominal")])
    report["tokens"] = report["input"] + report["output"]
    report["retries"] = report["calls"] - report["nominal"]
    return report


def analyze(rows, reps=10_000, seed=SEED):
    """Return only aggregate diagnostics and paired pointwise percentile intervals."""
    if type(reps) is not int or reps < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Need positive replicate count and nonnegative seed")
    rng = np.random.default_rng(seed)
    tasks = _pairs(rows)
    by_task, macro = {}, {}
    total = np.zeros(len(COLUMNS))
    for task in sorted(tasks):
        pairs = tasks[task]
        freq, _ = source_draws(pairs, rng, reps)
        by_task[task] = {}
        for writer in WRITERS:
            bank = _Bank([pair[writer] for pair in pairs])
            series = _draws(bank, freq)
            paid = bank.probe_work.sum(axis=0)
            total += paid
            by_task[task][writer] = {
                "counts": _counts(bank),
                "support": {
                    "all": _support(bank, "all", bank.full),
                    "unanimous": _support(bank, "unanimous", bank.unanimous),
                },
                "probe_acquisition": _bill(paid),
                **_summarize(series),
            }
            if writer == "olmo" and task in NEW:
                for k, x in series.items():
                    if k not in macro:
                        macro[k] = np.zeros_like(x)
                    macro[k] += x / len(NEW)
            del series
        del freq

    return {
        "seed": seed,
        "reps": reps,
        "rate_pct": RATE,
        "feature_cpu_usd_per_second": CPU_PRICE,
        "transfer_tasks": list(NEW),
        "probe_acquisition": _bill(total),
        "by_task": by_task,
        "joint_olmo": _summarize(macro) if set(NEW) <= set(tasks) else None,
    }
