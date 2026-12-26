"""One fixed development test of coordinated display for binary judges.

Run 'fit' before 'assess'. The latter verifies the full calibration record
before reading any evaluation reference, including the digest of every draw.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from consensus_data import (
    LABELS,
    PANELS,
    REFS,
    VOTES,
    complete,
    disputed,
    load,
    verified,
    write,
)

from fluoroscope.consensus import (
    events,
    fit_many,
    global_weights,
    matched_vertices,
    opportunity,
)

SEEDS = {"api": 26122611, "open": 26122612}
TRAINED = ("majority_fit", "consensus_fit", "selected")
METHODS = TRAINED + ("shared", "independent", "random_split", "cancel")
AUDITS = 4096
REPS = 2000
INNER = 32
LABELS_PAID = 25
METRICS = (
    "majority_coverage",
    "majority_accuracy",
    "unanimity",
    "wrong_per_1000",
    "risk",
)
CONTRASTS = (*METRICS, "equalized_wrong_per_1000")


def labels(cache, mask):
    # The two phases live in a single public parquet. Return only requested rows.
    # No direction, even an aggregate, is included in the earlier screen.
    table = pq.read_table(verified(cache, REFS), columns=["winner"])
    chosen = table.take(np.flatnonzero(mask)).column("winner").to_pylist()
    return np.asarray([LABELS.index(k) for k in chosen], dtype=np.int8)


def eligible(x, y):
    use = disputed(x)
    if use.sum() < LABELS_PAID:
        raise ValueError("Insufficient six-vote disagreements")
    return use & (y >= 0) & (y < 2)


def audit_rows(x, y):
    # human ties are spent labels. They do not contribute to the objective.
    out = np.zeros((len(x), 7, 4), dtype=np.int64)
    keep = eligible(x, y)
    out[keep] = events(x[keep], y[keep])
    return out


def sample_audits(rng, counts, ids, number):
    if len(ids) < LABELS_PAID:
        raise ValueError("Insufficient audit pool")
    # iid continuous keys give a uniform prefix without replacement
    take = np.argpartition(rng.random((number, len(ids))), LABELS_PAID - 1, axis=1)[
        :, :LABELS_PAID
    ]
    idx = ids[take]
    a = counts[idx].sum(axis=1)
    fit = fit_many(a)
    return idx, a, fit


def calibration(x, y, seed):
    rows = audit_rows(x, y)
    ids = np.flatnonzero(disputed(x))
    idx, a, fit = sample_audits(np.random.default_rng(seed), rows, ids, AUDITS)
    n = a[:, 0, 0] / 2
    scores = fit @ a
    # Check both the drift-free pilot identity and its direction on every draw.
    diff = scores[:, 0] - scores[:, 1]
    target = a[:, :4, 2].mean(1)
    if (
        not np.allclose(scores[:, :2, 2], target[:, None], atol=1e-10, rtol=0)
        or not np.allclose(diff[:, 1], 2 * diff[:, 3], atol=1e-10, rtol=0)
        or (diff[:, 1] < -1e-10).any()
    ):
        raise ArithmeticError("Calibration identities failed")
    fixed = global_weights(x[ids])
    weights = np.vstack([fit.mean(axis=0), fixed])
    rate = np.divide(diff[:, 1], 2 * n, out=np.zeros(len(n)), where=n > 0)
    result = {
        "seed": seed,
        "eligible": len(ids),
        "draws": AUDITS,
        "paid": LABELS_PAID,
        "usable_mean": float(n.mean()),
        "empty": int((n == 0).sum()),
        "pilot_majority_gap": float(rate.mean()),
        "pilot_nonzero_fraction": float(np.mean(rate > 1e-10)),
        "weights": dict(zip(METHODS, weights.tolist(), strict=True)),
        "ids_sha256": hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
        # Use a common rounding for portability of the numerical checksum.
        "policies_sha256": hashlib.sha256(
            np.rint(fit * 1e10).astype("<i8").tobytes()
        ).hexdigest(),
    }
    return result, (idx, fit, rows)


def prepare(board, cache):
    pilot = board.pilot
    y = labels(cache, pilot)
    records = {}
    fitted = {}
    for name, members in PANELS.items():
        x = board.subset(members)[pilot]
        if disputed(x).sum() < LABELS_PAID:
            records[name] = {"stop": "under 25"}
            continue
        records[name], fitted[name] = calibration(x, y, SEEDS[name])
    return records, fitted


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan, dtype=float), where=b > 0)


def rates(t):
    """Totals divided by the two orientations and the number of items."""
    a, b, c, d = np.moveaxis(t, -1, 0)
    return np.stack((a, ratio(b, a), c, 1000 * d, ratio(d, c)), axis=-1)


def contrast(t):
    """Compare the first two trained methods. Last statistic thins coverage."""
    x, y = rates(t[..., 0, :]), rates(t[..., 1, :])
    eq = 1000 * np.minimum(x[..., 2], y[..., 2]) * (x[..., 4] - y[..., 4])
    return np.concatenate((x - y, eq[..., None]), axis=-1)


def geometry(x, y):
    r = opportunity(x)
    table = events(x, y)[:, :4, :].sum(axis=0)
    v = matched_vertices(table[:, 2])
    profiles = (v @ table) / (2 * len(y))
    if not np.allclose(profiles[:, 2], r["coverage"], atol=1e-12, rtol=0):
        raise ArithmeticError("Unmatched coverage")
    span = float(np.ptp(profiles[:, 1]))
    if abs(span - 2 * np.ptp(profiles[:, 3])) > 1e-10 or span > r["max_range"] + 1e-10:
        raise ArithmeticError("Impossible range")
    return {
        **r,
        "vertices": len(v),
        "hindsight_range": span,
        "hindsight_wrong_range": float(np.ptp(profiles[:, 3])),
        "hindsight_gain": float(
            profiles[:, 1].max() - table[:, 1].mean() / (2 * len(y))
        ),
    }


def totals(x, y):
    ok = y < 2
    kept = ok & complete(x)
    out = np.zeros((len(x), 2, 1 + 7 * 4))
    for i, mask in enumerate((kept, ok)):
        out[mask, i, 0] = 1
        out[mask, i, 1:] = events(x[mask], y[mask]).reshape(-1, 28) / 2
    return out


def quantities(total):
    counts = total[..., 0]
    return total[..., 1:].reshape(*counts.shape, 7, 4) / counts[..., None, None]


def groups_by_row(g):
    return [np.flatnonzero(g == i) for i in np.unique(g)]


def resamples(
    seed, groups, eligible_ids, rows, test_groups, results, n=REPS, inner=INNER
):
    """Whole source questions are resampled, including all their comparisons."""
    rng = np.random.default_rng(seed + 100)
    index = [s[eligible_ids[s]] for s in groups_by_row(groups)]
    grouped = np.array([results[sub].sum(axis=0) for sub in groups_by_row(test_groups)])
    for _ in range(n):
        sampled = [index[k] for k in rng.integers(len(index), size=len(index))]
        holdout = grouped[rng.integers(len(grouped), size=len(grouped))].sum(axis=0)
        ids = np.concatenate(sampled)
        if len(ids) < LABELS_PAID or (holdout[:, 0] == 0).any():
            continue
        _, _, fits = sample_audits(rng, rows, ids, inner)
        yield ids, fits.mean(0), quantities(holdout)


def joint(seed, groups, eligible_ids, rows, test_groups, results, n=REPS, inner=INNER):
    # The two fitted policies are compared on exactly the same question groups.
    draws = resamples(seed, groups, eligible_ids, rows, test_groups, results, n, inner)
    resampled = [contrast(fit @ scores) for _, fit, scores in draws]
    if not resampled:
        raise ValueError("No valid resamples")
    return np.stack(resampled)


def value(x):
    return float(x) if np.isfinite(x) else None


def evaluate(board, cache, record, draws):
    y = labels(cache, np.ones(len(board.votes), bool))
    # Independently cross-check duplicated labels, only once all fits are fixed.
    refs = pq.read_table(
        verified(cache, VOTES), columns=["dataset_index", "human_winner"]
    )
    if any(
        LABELS[y[i]] != h
        for i, h in zip(refs[0].to_pylist(), refs[1].to_pylist(), strict=True)
    ):
        raise ValueError("Reference mismatch")
    pilot = board.pilot
    hold = ~pilot
    yt = y[hold]
    summaries = []
    intervals = []
    geometries = []
    report = {
        "decisive_references": int((y < 2).sum()),
        "check_references": int((yt < 2).sum()),
        "check_rows": int(hold.sum()),
        "pilot_groups": len(set(board.groups[pilot])),
        "check_groups": len(set(board.groups[hold])),
        "panels": {},
    }
    if set(board.groups[pilot]) & set(board.groups[hold]):
        raise ArithmeticError("Question leakage")
    for name, (idx, fit, rows) in draws.items():
        x = board.subset(PANELS[name])
        e = totals(x[hold], yt)
        raw = e.sum(axis=0)
        if (raw[:, 0] == 0).any():
            raise ValueError("Empty assessment")
        mass = quantities(raw)
        for label, mask in (("all", np.ones(len(x), bool)), ("check", hold)):
            keep = complete(x) & (y < 2) & mask
            geometries.append(
                {"panel": name, "subset": label, **geometry(x[keep], y[keep])}
            )
        w = np.array([record[name]["weights"][key] for key in METHODS])
        order = np.array([w @ p for p in mass])
        delta = contrast(order)
        if not np.allclose(
            delta[0, 1] + delta[0, 2], 0.002 * delta[0, 3], atol=1e-10, rtol=0
        ):
            raise ArithmeticError("Held-out identity failed")
        audits = contrast(fit[:, None, :, :] @ mass[None, :, :, :])
        boots = joint(
            SEEDS[name],
            board.groups[pilot],
            disputed(x[pilot]),
            rows,
            board.groups[hold],
            e,
        )
        for pop, kind in enumerate(("complete", "operational")):
            total = int(raw[pop, 0])
            for i, policy in enumerate(METHODS):
                s = rates(order[pop, i])
                summaries.append(
                    {
                        "panel": name,
                        "subset": kind,
                        "n": total,
                        "policy": policy,
                        "calls": 1 if policy == "selected" else 3,
                        **{k: value(num) for k, num in zip(METRICS, s, strict=True)},
                    }
                )
            for j, key in enumerate(CONTRASTS):
                item = {
                    "panel": name,
                    "subset": kind,
                    "metric": key,
                    "point": value(delta[pop, j]),
                }
                for k, dist in (("audit", audits), ("joint", boots)):
                    v = dist[:, pop, j]
                    v = v[np.isfinite(v)]
                    item[k + "_n"] = len(v)
                    item[k + "_low"], item[k + "_high"] = (
                        np.percentile(v, [2.5, 97.5]).tolist()
                        if len(v)
                        else (None, None)
                    )
                intervals.append(item)
        ok = {
            "majority_gain": bool(delta[0, 1] >= 0.01),
            "wrong_increase": bool(delta[0, 3] >= 5),
            "higher_risk": bool(delta[0, 4] > 0),
            "near_coverage": bool(abs(delta[0, 2]) <= 0.0025),
            "positive_lower_majority": bool(np.percentile(boots[:, 0, 1], 2.5) > 0),
            "positive_lower_errors": bool(np.percentile(boots[:, 0, 3], 2.5) > 0),
            "operational_increase": bool(delta[1, 3] > 0),
        }
        report["panels"][name] = {
            "failed_refits": REPS - len(boots),
            "screen_attempts": int(pilot.sum() * 6),
            "check_attempts": int(hold.sum() * 6),
            "criteria": ok,
            "pass": all(ok.values()),
        }
    report["advance"] = report["panels"].get("api", {}).get("pass", False)
    return report, {
        "policies": summaries,
        "contrasts": intervals,
        "attainable": geometries,
    }


def run(cache, out, phase):
    board = load(cache)
    fitted, draws = prepare(board, cache)
    path = out / "fit.json"
    if phase == "fit":
        out.mkdir(exist_ok=True, parents=True)
        data = json.dumps(fitted, allow_nan=False, indent=2) + "\n"
        if path.exists() and data != path.read_text():
            raise ValueError("Existing fit differs")
        path.write_text(data)
        for k, (ids, weights, _) in draws.items():
            np.savez_compressed(
                cache / (k + "-draws.npz"), pilot_positions=ids, weights=weights
            )
        print("Pilot fits recorded")
    else:
        expected = json.loads(path.read_bytes())
        for k, fit in fitted.items():
            if k not in expected or set(fit) != set(expected[k]):
                raise ValueError("Missing fit")
            for key, val in fit.items():
                if key == "weights":
                    for method, w in val.items():
                        np.testing.assert_allclose(
                            w, expected[k][key][method], rtol=0, atol=1e-12
                        )
                elif isinstance(val, float):
                    np.testing.assert_allclose(
                        val, expected[k][key], rtol=0, atol=1e-12
                    )
                elif val != expected[k][key]:
                    raise ValueError("Audit results changed")
        if set(fitted) != set(expected):
            raise ValueError("Panel change")
        decision, tables = evaluate(board, cache, expected, draws)
        for k, rows in tables.items():
            write(out / (k + ".csv"), rows)
        (out / "decision.json").write_text(
            json.dumps(decision, indent=2, allow_nan=False) + "\n"
        )
        print("Advance", decision["advance"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("phase", choices=("fit", "assess"))
    a = p.parse_args()
    run(a.cache, a.out, a.phase)
