"""Post-seal analysis. Files supplied only by the gated local join or a synthetic test."""

from collections import Counter
from math import sqrt
import numpy as np
from scipy.stats import beta

from study import must
from common import records
from reference import fluoroscope_drafts as ref
from design import Z, completion, controlled
from allocation import B, SEED, EPS, weights, interval, operational
from audits import oracle, cost_oracle
from policies import evaluate, NAMES, IX, COMPARISONS, state
from mechanisms import P_GRID, natural, advice, matched, CLOSE


def independent(rows, work, arrays, data, complete):
    """Exact assignment, inclusion-exclusion, rational mixture, work and advice audits."""
    rate = oracle.matched_rate(rows)
    signed = []
    count = 0
    compare = []
    costs = []
    controls = []
    for row, c in zip(rows, work, strict=True):
        mass = oracle.policies(row, rate)
        expected = cost_oracle.costs(row, c, rate)
        compare.append([mass[name] for name in NAMES])
        costs.append(
            [
                [
                    expected[name][k]
                    for k in (
                        "requests",
                        "retries",
                        "layout",
                        "input",
                        "generated",
                        "seconds",
                        "calls",
                        "tokens",
                    )
                ]
                for name in NAMES
            ]
        )
        lo, hi = completion(row["votes"])
        signed.append((lo, hi) if row["label"] else (-hi, -lo))
        if all(None not in pair for pair in row["signals"]):
            values = []
            for p in P_GRID:
                direct = controlled(row["signals"], row["label"], p)
                exact = oracle.controlled(row, p)
                values.append([*direct, *map(float, exact)])
                count += 1
            controls.append(values)
    test = np.stack([arrays[k] for k in NAMES], axis=1)
    np.testing.assert_allclose(test[:, :, :3], compare, **CLOSE)
    np.testing.assert_allclose(test[:, :, 6:], costs, **CLOSE)
    np.testing.assert_allclose(test[:, :, 5], test[:, :, 6], **CLOSE)
    cells = np.array(signed)
    x, y = data["votes"], data["label"]
    ok, lo, hi = ref.completion_bounds(x)
    np.testing.assert_array_equal(complete, ok)
    np.testing.assert_array_equal(cells[:, 0], np.where(y, lo, -hi))
    np.testing.assert_array_equal(cells[:, 1], np.where(y, hi, -lo))
    truth = arrays["distributed"][complete, 0] - arrays["shared"][complete, 0]
    np.testing.assert_allclose(truth * 6, cells[complete, 0], **CLOSE)
    mask = (data["signals"] >= 0).all((1, 2))
    if controls:
        cs = np.array(controls)
        np.testing.assert_allclose(cs[:, :, :2], cs[:, :, 2:], **CLOSE)
        for i, p in enumerate(P_GRID):
            a, b = ref.stress(data["signals"][mask], y[mask], p)
            np.testing.assert_allclose(a, cs[:, i, 0], **CLOSE)
            np.testing.assert_allclose(b, cs[:, i, 1], **CLOSE)
    return dict(
        assignment_masses=len(rows) * len(NAMES) * 3,
        cost_values=len(rows) * len(NAMES) * 8,
        controlled_pairs=count,
        completion_pairs=len(rows),
        complete_equality_cases=int(complete.sum()),
        verified=True,
    )


def histogram(rows, arrays):
    """Release aggregate sufficient counts for both adaptive accuracy tests, including nulls."""
    counters = Counter()
    valid, dispute = state(rows)
    for i in range(len(rows)):
        mode = "invalid" if not valid[i] else "disputed" if dispute[i] else "unanimous"
        w = int(arrays["writer"][i, 0]) if valid[i] else None
        c, e, f = np.rint(arrays["distributed"][i, :3] * 6).astype(int).tolist()
        counters[(mode, w, c, e, f)] += 1
    return [
        dict(stratum=k[0], writer_correct=k[1], correct=k[2], incorrect=k[3], defer=k[4], n=n)
        for k, n in sorted(counters.items())
    ]


def matched_adaptive(rows, arrays, complete):
    """Re-estimate the random rate on each matched sample and replicate of it."""
    out = {}
    for k in COMPARISONS:
        mask = complete & (arrays[k][:, 2] < EPS)
        n = int(mask.sum())
        if n == 0:
            out[k] = dict(n=0)
            continue
        a = arrays["adaptive"][mask, 0]
        if k != "random":
            v = arrays[k][mask, 0]
            out[k] = dict(
                n=n, adaptive=float(a.mean()), comparator=float(v.mean()), effect=matched(a - v)
            )
            continue
        select = [r for r, flag in zip(rows, mask, strict=True) if flag]
        omega, _ = weights([r["group"] for r in select])
        _, t = state(select)
        rate = omega @ t.astype(float)
        score = omega @ arrays["writer"][mask, 0] + rate * (
            omega @ (arrays["distributed"][mask, 0] - arrays["writer"][mask, 0])
        )
        d = interval(omega @ a - score)
        out[k] = dict(
            n=n,
            adaptive=float(a.mean()),
            comparator=float(score[0]),
            estimate_rate=float(rate[0]),
            effect=dict(
                n=n,
                gain_pp=100 * d["mean"],
                paired_percentiles_pp=None if n < 2 else [d["low"] * 100, d["high"] * 100],
            ),
        )
    return out


def collapse_links(groups, links, mask):
    """Take transitive closure on the full in-roster graph before selecting complete groups."""
    roots = {g: g for g in groups}

    def top(g):
        while g != roots[g]:
            g = roots[g]
        return g

    for e in links:
        a, b = e["left"], e["right"]
        if a in roots and b in roots:
            roots[top(a)] = top(b)
    pairs = []
    head = {}
    for g, ok in zip(groups, mask, strict=True):
        if ok:
            h = head.setdefault(top(g), g)
            if h != g:
                pairs.append(dict(left=h, right=g))
    return pairs


def source_inference(groups, complete, delta, links, reference, rms):
    n = int(complete.sum())
    change = int(np.count_nonzero(abs(delta) > EPS))
    truth = reference["primary_distinct_minus_shared"]
    # Independent calculation of the original support bootstrap in signed sixths.
    vals, counts = np.unique(np.rint(delta * 6).astype(int), return_counts=True)
    draws = np.random.default_rng(SEED).multinomial(n, counts / n, size=B)
    interval_pp = np.percentile((draws @ vals) * (100 / (6 * n)), [2.5, 97.5])
    np.testing.assert_allclose(interval_pp, truth["paired_percentiles_pp"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(100 * delta.mean(), truth["gain_pp"], **CLOSE)
    if change < 20:
        cp = 100 / 3 * (beta.ppf(0.95, change + 1, n - change) if change < n else 1.0)
        np.testing.assert_allclose(
            cp, reference["rare_changes_absolute_population_ceiling_pp_95_iid"], atol=1e-8
        )
    keys = [g for g, ok in zip(groups, complete, strict=True) if ok]
    linked, components = weights(keys, collapse_links(groups, links, complete))
    lo, hi = truth["paired_percentiles_pp"]
    return dict(
        pilot_rms_upper=rms,
        mde_pp=100 * Z * rms / sqrt(n),
        complete=n,
        nonzero=change,
        positive=bool(lo > 100 * EPS),
        negative=bool(hi < -100 * EPS),
        exceeds_one_pp=bool(lo > 1 + 100 * EPS),
        inside_one_pp=bool(lo > -1 + 100 * EPS and hi < 1 - 100 * EPS),
        excludes_target=bool(hi < 1 - 100 * EPS),
        zero_empirical_spread=bool(len(vals) == 1),
        independent_interval_pp=interval_pp.tolist(),
        linked_components=components,
        linked_primary=interval(linked @ delta),
    )


def analyze(ballots, auxiliary, rms, links):
    data = ref.read(ballots, False)
    rows = list(records(ballots))
    aux = list(records(auxiliary))
    must([r["id"] for r in rows] == [r["id"] for r in aux], "Ballot and cost order")
    groups = [r["group"] for r in rows]
    complete = (data["votes"] >= 0).all((1, 2))
    meta = [a["meta"] for a in aux]
    np.testing.assert_array_equal(complete, [m["complete"] for m in meta])
    work = [a["work"] for a in aux]
    arrays = evaluate(rows, work)
    report = ref.score(data)
    result = dict(
        n=len(rows),
        yes=int(data["label"].sum()),
        replicates=B,
        seed=SEED,
        reference=report,
        recount=independent(rows, work, arrays, data, complete),
        operational=operational(rows, arrays),
        adaptive_counts=histogram(rows, arrays),
        matched=matched_adaptive(rows, arrays, complete),
        advice=advice(data, groups),
        categories=dict(Counter(m["category"] for m in meta)),
        duplicates={
            k: sum(m[k] for m in meta)
            for k in ("duplicate_comparisons", "chains_different", "votes_different")
        },
    )
    linked = operational(rows, arrays, links)
    result["linked_adaptive"] = {
        k: linked[k]
        for k in ("components", "comparisons", "rate", "adaptive_vs_distributed_margin")
    }
    if complete.sum() >= 2:
        delta = (arrays["distributed"] - arrays["shared"])[complete, 0]
        result.update(
            natural=natural(data, meta, complete, arrays),
            primary=source_inference(groups, complete, delta, links, report, rms),
        )
        for k, v in report["operational_including_deferrals"].items():
            arm = "distributed" if k == "distinct" else k
            totals = result["operational"]["totals"][arm]
            np.testing.assert_allclose(totals["coverage"]["mean"], v["coverage"], **CLOSE)
            np.testing.assert_allclose(
                totals["conditional"]["mean"], v["majority_agreement_when_answered"], **CLOSE
            )
            np.testing.assert_allclose(
                1000 * totals["yes_error"]["mean"], v["wrong_unanimous_yes_per_1000"], **CLOSE
            )
        nc = result["natural"]
        np.testing.assert_allclose(
            nc["routing_minus_copy"]["gain_pp"],
            report["routing_effect_minus_pure_copying"]["gain_pp"],
            **CLOSE,
        )
    paired, _ = weights(groups)
    for a, b in (
        ("distributed", "shared"),
        ("pooled", "shared"),
        ("distributed", "writer"),
        ("distributed", "blind_panel"),
    ):
        d = arrays[a] - arrays[b]
        result.setdefault("operational_pairs", {})[a + "_minus_" + b] = {
            k: interval(paired @ d[:, IX[k]]) for k in ("correct", "incorrect", "defer")
        }
    return result
