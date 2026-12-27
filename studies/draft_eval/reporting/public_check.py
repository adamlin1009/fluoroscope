"""Recount the exported frequencies without importing the experiment or reading private data."""

import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parents[1]
TASKS = {"tabfact": 1700, "boolq": 1200}
TRIALS = 5000
SEED = 271901


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def ensure(condition, why):
    if not condition:
        raise ValueError(why)


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-9)


def verified_files():
    f = HERE / "frozen.json"
    j = HERE / "predictions/joint.json"
    lock = read(f)["frozen"]
    for path, h in lock["files"].items():
        ensure(sha(HERE.parents[1] / path) == h, "Changed protocol input " + path)
    joint = read(j)
    ensure(
        joint["freeze"] == sha(f) and joint["rosters"] == lock["rosters"],
        "Joint and pre-inference receipts differ",
    )
    for k, p in (("checks", "checks"), ("review", "decision"), ("formats", "format-audit")):
        ensure(joint[k] == sha(j.parent / (p + ".json")), "Missing blind check " + p)
    summary = read(HERE / "results/summary.json")
    log = summary["access"]["log"]
    ensure(log["predictions"] == sha(j) and log["frozen"] == sha(f), "Missing results linkage")
    ensure(read(f)["timestamp"] < joint["sealed_at"] <= log["opened"], "Release order")
    data = {}
    for task, n in TASKS.items():
        p = HERE / "results" / (task + ".json")
        ensure(summary["tasks"][task] == sha(p), "Analysis digest mismatch")
        data[task] = read(p)
        ensure(data[task]["n"] == n == joint["predictions"][task]["n"], "Roster length")
        ensure(
            data[task]["natural"]["n"] == joint["predictions"][task]["complete"], "Primary length"
        )
    return data


def primary(r):
    cells = r["natural"]["histogram"]
    values = np.array(sorted(map(int, cells)))
    counts = np.array([cells[str(k)] for k in values])
    n = int(counts.sum())
    x = r["reference"]["primary_distinct_minus_shared"]
    ensure(
        x["n"] == n
        and x["helped"] == sum(counts[values > 0])
        and x["hurt"] == sum(counts[values < 0]),
        "Primary counts",
    )
    check(counts @ values / (6 * n) * 100, x["gain_pp"])
    check(counts @ abs(values) / (6 * n) * 100, r["reference"]["absolute_gain_ceiling_pp"])
    support = values[counts > 0]
    b = np.random.default_rng(SEED).multinomial(n, counts[counts > 0] / n, size=TRIALS)
    ci = np.quantile(b @ support * 100 / (6 * n), [0.025, 0.975])
    check(ci, x["paired_percentiles_pp"])
    joint = r["natural"]["shared_copy_and_review_joint"]
    copy = extra = denom = 0
    for key, count in joint.items():
        delta, baseline = map(int, key.split(","))
        denom += count
        copy += baseline * count
        extra += (delta - baseline) * count
    ensure(denom == n, "Copy denominator")
    check(copy * 100 / (n * 6), r["natural"]["writer_minus_copy"]["gain_pp"])
    check(extra * 100 / (n * 6), r["reference"]["routing_effect_minus_pure_copying"]["gain_pp"])
    k = int(sum(counts[values != 0]))
    if k < 20:
        check(
            beta.ppf(0.95, k + 1, n - k) * 100 / 3,
            r["reference"]["rare_changes_absolute_population_ceiling_pp_95_iid"],
        )
    return {"n": n, "effect_pp": float(counts @ values / (6 * n) * 100), "interval_pp": ci.tolist()}


def allocation(r):
    groups = r["adaptive_counts"]
    n = r["n"]
    totals = r["operational"]
    f = np.array([g["n"] for g in groups])
    v = np.array([e["stratum"] != "invalid" for e in groups], float)
    t = np.array([e["stratum"] == "disputed" for e in groups], float)
    writer = np.array(
        [
            [g["writer_correct"], 1 - g["writer_correct"], 0]
            if g["writer_correct"] is not None
            else [0, 0, 1]
            for g in groups
        ],
        float,
    )
    d = np.array([[g[k] for k in ("correct", "incorrect", "defer")] for g in groups], float) / 6
    a = writer + t[:, None] * (d - writer)
    check(d.sum(axis=1), 1.0)
    ensure(f.sum() == n and f @ v == totals["valid"] and f @ t == totals["disputed"], "Support")
    # The public histogram permutes source order. Re-sampling its support is
    # distributionally equivalent but gives different Monte Carlo realizations.
    draw = np.random.default_rng(SEED).multinomial(n, f / n, size=TRIALS)
    w = np.vstack([f, draw]) / n
    rates = np.divide(w @ t, w @ v, out=np.zeros(len(w)), where=w @ v > 0)
    policies = {
        "writer": w @ writer,
        "distributed": w @ d,
        "adaptive": w @ a,
        "random": w @ writer + rates[:, None] * (w @ (d - writer)),
    }
    out = {}
    for name, vec in policies.items():
        check(
            vec[0], [totals["totals"][name][k]["mean"] for k in ("correct", "incorrect", "defer")]
        )
        if name != "adaptive":
            di = policies["adaptive"][:, 0] - vec[:, 0]
            check(di[0], totals["comparisons"][name]["correct"]["mean"])
            out[name] = dict(
                effect_pp=float(100 * di[0]),
                histogram_resample_pp=np.percentile(100 * di[1:], [2.5, 97.5]).tolist(),
            )
    check(3 + 3 * (f @ t / n), totals["totals"]["adaptive"]["nominal"]["mean"])
    check(3 + 3 * (f @ t / n), totals["totals"]["random"]["nominal"]["mean"])
    check(rates[0], totals["rate"]["mean"])
    for k, part in (("disputed", t), ("unanimous", v - t)):
        u = f * part
        for metric, h in (
            ("rescued", writer[:, 1] * d[:, 0]),
            ("spoiled", writer[:, 0] * d[:, 1]),
            ("lost_to_deferral", writer[:, 0] * d[:, 2]),
            ("net", d[:, 0] - writer[:, 0]),
        ):
            check(u @ h / n, totals["strata"][k][metric]["all"]["mean"])
    return out


def advice(r):
    xx = r["advice"]
    for line in xx["curve"]:
        p = line["p"]
        a = b = 0.0
        for opt in xx["patterns"]:
            k = opt["pattern"].count("1")
            value = opt["correct_on_complete"] / xx["complete"]
            b += p**k * (1 - p) ** (3 - k) * value
            a += ((1 - p) * (k == 0) + p * (k == 3)) * value
        check(a, line["shared"]["complete_accuracy"])
        check(b, line["independent"]["complete_accuracy"])
        check((b - a) * 100, line["complete_gain"]["gain_pp"])
    return len(xx["curve"])


def check_all():
    return {
        k: dict(primary=primary(v), adaptive_minus=allocation(v), advice_settings=advice(v))
        for k, v in verified_files().items()
    }


if __name__ == "__main__":
    print(json.dumps(check_all(), indent=2))
