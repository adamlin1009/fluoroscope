"""PA1 estimands, equal-task integration and paired whole-source uncertainty."""

from collections import defaultdict
from itertools import product
import csv
import json
from pathlib import Path

import numpy as np

from studies.draft_visibility.archive import coded, load
from studies.draft_visibility.retrospective import averages
from studies.review_or_resample.analysis import PUBLIC, WRITERS, READERS
from .design import A, B, C, E, F, U, W, TOTAL, FIELDS, require
from .replay import BLIND, Bank, source_masses

SEED = 731301
REPS = 10_000
HERE = Path(__file__).resolve().parent
SUITES = {
    "all": PUBLIC,
    **{t: (t,) for t in PUBLIC},
    **{"without_" + t: tuple(k for k in PUBLIC if t != k) for t in PUBLIC},
}
WRITER_SETS = {"both": WRITERS, **{w: (w,) for w in WRITERS}}
CORE = ("A", "B", "later", "earlier")
GUARDS = (*BLIND, "blind_random")
BENCHMARKS = ("A", "B", "unaided", "gemma", "writer", "pair")
METRICS = (*FIELDS, "issued", "risk", "issued_accuracy")


def clean(x):
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return round(float(x), 12) if np.isfinite(x) else None
    return x


def write_tables(path, tables):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (path / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for r in rows:
                require(r.keys() == rows[0].keys(), "Inconsistent CSV fields " + name)
                writer.writerow({k: clean(v) for k, v in r.items()})


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8"
    )


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 1e-13)


def interval(x):
    """Row zero is the point. Undefined conditional draws withhold both endpoints."""
    undefined = int(np.sum(~np.isfinite(x[1:])))
    q = (np.nan, np.nan)
    if not undefined and len(x) > 1 and np.isfinite(x[0]):
        q = np.quantile(x[1:], [0.025, 0.975])
    return dict(estimate=x[0], low=q[0], high=q[1], undefined=undefined)


def read():
    archive = load()
    links, banks = {}, {}
    seen = set()
    for t in PUBLIC:
        tab = archive.tables[t]
        labels = np.array([archive.truth[uid] for uid in archive.ids[t]], np.int8)
        clusters = [archive.clusters[g] for g in tab.groups[tab.group_index]]
        require(set(clusters).isdisjoint(seen), "Cross-task source cluster")
        seen.update(clusters)
        links[t] = np.array(clusters)
        for w, recovered in product(WRITERS, (False, True)):
            banks[t, w, recovered] = Bank(*coded(tab.writers[w], recovered), labels)
    return archive, links, banks


def raw_counts(banks, links):
    """Counts refer to bank positions or grids, not independent trials."""
    out = []
    for (t, w, recovered), b in banks.items():
        h = b.hist
        common = np.rint(b.common().sum(0) * 20).astype(int)
        counts = dict(
            task=t,
            writer=w,
            format="recovered" if recovered else "natural",
            inputs=len(b.drafts),
            components=len(set(links[t])),
            trigger_inputs=int(b.trigger.any(1).sum()),
            trigger_components=len(set(links[t][b.trigger.any(1)])),
            starts=b.trigger.size,
            invalid=common[F],
            stop_correct=common[C],
            stop_wrong=common[E],
            splits=len(b.source),
            complete=b.good.sum(),
            incomplete=(~b.good).sum(),
            majority_right=b.right.sum(),
            moved=(b.good & (b.gap[:, C] != 0)).sum(),
            missed=(b.good & (b.cycle[:, C] != 0)).sum(),
            copy_grids=np.all(b.grid == b.votes[:, None, :], axis=(1, 2)).sum(),
            invalid_writer_slots=(b.drafts == 2).sum(),
        )
        require(common[:3].sum() + len(b.source) == b.trigger.size, "Trigger census")
        for k, r in enumerate(READERS):
            used = np.zeros_like(b.drafts, bool)
            used[b.source[:, None], b.slots] = True
            fail = b.reads[:, k, :] == 2
            counts[r + "_used_cells"] = used.sum()
            counts[r + "_failed_used"] = (fail & used).sum()
            counts[r + "_failed_occurrences"] = (b.grid[:, k] == 2).sum()
            counts[r + "_unaided_failed_inputs"] = ((b.blind[:, k] == 2) & b.trigger.any(1)).sum()
        for j, policy, n in ((A, "A", 9), (B, "B", 18)):
            counts[policy + "_assignments"] = n * len(h)
            for k, item in enumerate(FIELDS):
                counts[policy + "_" + item] = int(h[:, j, k].sum() // (TOTAL // n))
        out.append(counts)
    return out


def source_data(banks):
    return {(t, w, mode): source_masses(b, not mode) for (t, w, mode), b in banks.items()}


def bootstrap(data, links, reps=REPS):
    """Use the DV1 paired sampler for the entire vector within a task at once."""
    rng = np.random.default_rng(SEED)
    result = {}
    for t in sorted(links):
        cols = {}
        for w, mode in product(WRITERS, (False, True)):
            for name, arr in data[t, w, mode].items():
                cols[w, mode, name] = arr.reshape(len(arr), -1)
        matrix = np.column_stack(list(cols.values()))
        draws = averages(matrix, links[t], rng, reps)
        require(np.isfinite(draws).all(), "Missing source contribution")
        j = 0
        for (w, mode, name), arr in cols.items():
            k = j + arr.shape[1]
            result.setdefault((t, w, mode), {})[name] = draws[:, j:k] if k > j + 1 else draws[:, j]
            j = k
    return result


def pool(draws, tasks, writers, mode):
    """Pool unnormalized per-screen contributions, keeping replicate alignment."""
    members = [draws[t, w, mode] for t, w in product(tasks, writers)]
    if len(members) == 1:
        return members[0]
    return {key: sum(x[key] for x in members) / len(members) for key in members[0]}


def info(raw, exposed):
    numerator = np.column_stack((raw, raw[:, C] + raw[:, E], raw[:, W], raw[:, C]))
    denom = np.column_stack((*([exposed] * 6), raw[:, U], raw[:, C] + raw[:, E]))
    rate = divide(numerator, denom)
    return rate, numerator[0], denom[0]


def report(values, tables, scope, writer, mode):
    """Records probabilities throughout. All contrasts are left minus right."""
    meta = dict(scope=scope, writer=writer, format="recovered" if mode else "natural")
    summary = scope == "all" and writer == "both"
    omission = scope.startswith("without_")
    split = values["split/n"]
    screened = np.ones_like(split)
    for name, x in (
        ("trigger", split),
        ("invalid", values["common"][:, F]),
        ("stop_correct", values["common"][:, C]),
        ("stop_wrong", values["common"][:, E]),
        ("complete_split", values["complete/n"]),
    ):
        tables["exposure"].append(dict(**meta, metric=name, **interval(x)))
    if not mode and not omission:
        for name, x in values.items():
            if name.startswith("diagnostic/"):
                key = name.split("/")[1]
                subset = (
                    "complete"
                    if key
                    in {"moved", "old_missed", "old_moved", "abs_yes", "oracle", "cycle_abs_yes"}
                    else "split"
                )
                den = values[subset + "/n"]
                tables["movement"].append(
                    dict(
                        **meta,
                        subset=subset,
                        metric=key,
                        numerator=x[0],
                        denominator=den[0],
                        **interval(divide(x, den)),
                    )
                )
    for tag in ("split", "screened", "service", "complete", "incomplete"):
        part = "split" if tag in {"service", "screened"} else tag
        den = screened if tag in {"service", "screened"} else values[part + "/n"]
        results = {}
        for k, q in values.items():
            if not k.startswith(part + "/") or k == part + "/n":
                continue
            arm = k.split("/")[1]
            if (omission or (tag != "split" and not summary)) and arm not in ("A", "B"):
                continue
            if mode and not summary and arm not in CORE:
                continue
            raw = q + values["common"] if tag == "service" else q
            x, num, denom = info(raw, den)
            results[arm] = x
            for j, metric in enumerate(METRICS):
                tables["policies"].append(
                    dict(
                        **meta,
                        stage=tag,
                        arm=arm,
                        metric=metric,
                        numerator=num[j],
                        denominator=denom[j],
                        **interval(x[:, j]),
                    )
                )

        pairs = [("A", "B"), ("later", "earlier"), ("copy_A", "copy_B")]
        if tag == "split" and not omission:
            if not mode and (scope == "all" or writer == "both"):
                pairs.extend(product(GUARDS, BENCHMARKS))
            if summary:
                pairs.extend(
                    product(
                        ("A", "B"),
                        ("iid", "shared", "distributed", "pair", "unaided", "gemma", "writer"),
                    )
                )
                pairs.extend([("distributed", "B"), ("shared", "B")])
        for left, right in pairs:
            if left not in results or right not in results:
                continue
            lhs, rhs = results[left], results[right]
            z = lhs - rhs
            q = np.minimum(lhs[:, U], rhs[:, U])
            matched = q * z[:, 6]
            for j, metric in enumerate((*METRICS, "matched_unsafe")):
                vals = matched if j == len(METRICS) else z[:, j]
                rec = dict(
                    **meta, stage=tag, left=left, right=right, metric=metric, **interval(vals)
                )
                tables["contrasts"].append(rec)
            if (left, right) == ("A", "B"):
                for key, x in (
                    ("common_coverage", q),
                    ("matched_A", q * lhs[:, 6]),
                    ("matched_B", q * rhs[:, 6]),
                    ("risk_term", z[:, 6] * (lhs[:, U] + rhs[:, U]) / 2),
                    ("coverage_term", z[:, U] * (lhs[:, 6] + rhs[:, 6]) / 2),
                ):
                    tables["matching"].append(dict(**meta, stage=tag, metric=key, **interval(x)))
    if mode or omission:
        return
    for key, subset in values.items():
        if not key.endswith("/n"):
            continue
        nm = key.split("/")[0]
        if not summary and nm not in {
            "complete",
            "incomplete",
            "majority_right",
            "majority_wrong",
            "exact_copy",
            "noncopy",
            "no_copy_rows",
        }:
            continue
        d = values[nm + "/A"] - values[nm + "/B"]
        for j, y in enumerate(("share", *FIELDS)):
            numerator = subset if j == 0 else d[:, j - 1]
            within = divide(numerator, subset) if j else divide(subset, split)
            row = dict(
                **meta,
                subset=nm,
                metric=y,
                numerator=numerator[0],
                mass=subset[0],
                **interval(divide(numerator, split)),
            )
            row.update({"within_" + k: v for k, v in interval(within).items()})
            tables["strata"].append(row)
    for key, control in values.items():
        if not key.startswith("control/"):
            continue
        nm = key.split("/")[1]
        subset = {"right": "majority_right", "wrong": "majority_wrong", "complete": "complete"}.get(
            nm.split("_")[-1], "split"
        )
        observed = values[subset + "/A"] - values[subset + "/B"]
        for j, metric in enumerate(FIELDS):
            if not summary and j not in (C, W):
                continue
            x = divide(control[:, j], values[subset + "/n"])
            diff = divide(observed[:, j] - control[:, j], values[subset + "/n"])
            rec = dict(**meta, control=nm, metric=metric, **interval(x))
            rec.update({"observed_minus_" + k: v for k, v in interval(diff).items()})
            tables["controls"].append(rec)


def results(draws):
    out = defaultdict(list)
    for name, tasks in SUITES.items():
        for w, writers in WRITER_SETS.items():
            for mode in (False, True):
                if name.startswith("without_") and (w != "both" or mode):
                    continue
                report(pool(draws, tasks, writers, mode), out, name, w, mode)
    pooled = pool(draws, PUBLIC, WRITERS, False)
    alt = pool(draws, PUBLIC, WRITERS, True)
    for j, metric in enumerate(FIELDS):

        def effect(v, k=j):
            return divide(v["split/A"][:, k] - v["split/B"][:, k], v["split/n"])

        out["recovery"].append(dict(metric=metric, **interval(effect(alt) - effect(pooled))))
    return out
