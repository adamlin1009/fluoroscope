"""Invented inputs only. No scorer fixtures are copied from the study."""

import copy
import json
from itertools import permutations, product

import numpy as np
import pytest

from studies.review_value.evaluation import analyze
from studies.review_value.evaluation.bank import (
    COLUMNS,
    LAT,
    Arm,
    beta_stop,
    extra_actions,
    mass,
    panel,
    stage,
)
from studies.review_value.evaluation.ranking import Rank, source_draws
from studies.review_value.evaluation.schema import CPU_PRICE, RATES, validate
from studies.review_value.evaluation.tables import align


def cost(j=1, calls=1):
    return dict(calls=calls, input=j * 11, output=j, cached=j * 2, seconds=j / 10, usd=j / 1e4)


def invented(c, i, w, world=0):
    t = i % 4
    first = [[0, 0, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]][t]
    votes = [*first, 0, 1, 1]
    reviews = [[int(t != 1)] * 6 for _ in range(3)]
    if t >= 2:
        reviews[2][0] = None
    fourth = i % 3 == 0
    row = {
        "corpus": c,
        "writer": w,
        "label": 1,
        "id": f"{c}-private-id-{i}-{world}",
        "group": f"{c}-private-group-{i}",
        "family": f"private-family-{i % 2}",
        "pred": {"value": [0.9, 0.3, 0.2, -0.4][t], "risk": [0.1, 0.9, 0.4, 0.2][t]},
        "feature_s": 0.02,
        "feature_wall_s": 0.03,
        "confidence": [None, -2.0, -3.0, -4.0][t],
        "drafts": votes,
        "reads": reviews,
        "blind": [1, 1, 0],
        "solo": 0,
        "fourth": [0] * 6 if fourth else None,
        "cost": {
            "drafts": [cost(j) for j in range(1, 7)],
            "reads": [[cost(3 * i + j + 1) for j in range(6)] for i in range(3)],
            "blind": [cost(), cost(), cost()],
            "solo": cost(),
            "fourth": [cost() for _ in range(6)] if fourth else None,
        },
    }
    if w == "qwen":
        row["pred"]["value"], row["pred"]["risk"] = row["pred"]["risk"], row["pred"]["value"] + 0.05
        row["pred"]["risk"] = max(0, row["pred"]["risk"])
    for k in ("reads", "blind", "solo", "fourth"):
        r = "recovered" if k == "reads" else k + "_recovered"
        row[r] = copy.deepcopy(row[k])
        row["cost"][r] = copy.deepcopy(row["cost"][k])
    if t >= 2:
        row["recovered"][2][0] = 1
        row["cost"]["recovered"][2][0] = cost(8, 2)
    return row


def sample(c="scitail", n=4):
    return [
        invented(c, i, w, j)
        for w in ("olmo", "qwen")
        for i in range(n)
        for j in range(3 if c == "stints" else 1)
    ]


def invalidate(r, j):
    r["drafts"][j] = None
    if j < 3:
        r.update(pred=None, confidence=None, feature_s=0, feature_wall_s=0)
    for k in ("reads", "recovered"):
        for i in range(3):
            r[k][i][j] = None
            r["cost"][k][i][j] = cost(0, 0)
    if r["fourth"]:
        for k in ("fourth", "fourth_recovered"):
            r[k][j] = None
            r["cost"][k][j] = cost(0, 0)


def test_exact_rates_overlap_decomposition_and_units():
    rows = sample()
    result = analyze(rows, reps=20)
    assert result["primary_pp"] is None
    assert "private" not in json.dumps(result, allow_nan=False)
    d = result["by_task"]["scitail"]["olmo"]
    assert d["never"]["correct"] == 0.5
    assert d["always"]["defer"] == pytest.approx(1 / 6)
    x, y = (d["curves"][axis]["10"] for axis in ("value", "risk"))
    assert x["unanimous_corrected"] == pytest.approx(0.1)
    assert x["unanimous_detected"] == pytest.approx(0.1)
    assert y["unanimous_spoiled"] == pytest.approx(0.1)
    assert x["per_1000"]["correct"] == pytest.approx(600.0)
    assert d["contrasts_pp"]["10"]["value_minus_risk"][0] == pytest.approx(20.0)
    z = d["targeting"]
    assert z["contributing_groups"] == 2
    assert z["expected_common"] == 0
    assert z["attribution"]["net"] == pytest.approx(0.2)
    assert x["nominal"] == pytest.approx(3.3)
    assert x["feature_s"] == 0.02
    assert x["latency"] == pytest.approx(0.3 + 0.03 + 0.1 * 0.8)
    assert x["usd"] == pytest.approx(0.0006 + 0.1 * 0.0015 + CPU_PRICE * 0.02)
    assert d["rate_matched_random"]["reviewed"] == d["disagreement"]["reviewed"] == 0.5
    for axis, points in d["curves"].items():
        for key, table in points.items():
            assert table["reviewed"] == pytest.approx(int(key) / 100)
            assert table["correct"] + table["wrong"] + table["defer"] == pytest.approx(1.0)
            assert table["net"] == pytest.approx(
                table["corrected"] - table["lost"] - table["spoiled"]
            )
            assert table["net"] == pytest.approx(
                table["detected"] - table["panel_wrong"] - table["panel_defer"]
            )
            assert d["gain_pp"][key][axis][0] == pytest.approx(100 * table["net"])
    assert d["actions"]["recovered"]["value"]["100"]["defer"] == 0
    assert d["actions"]["recovered"]["value"]["100"]["calls"] > 6
    assert d["calibration"]["risk"]["auroc"] == 0.25
    assert d["strata"]["unanimous"]["fixed_10"]["value"]["net"] == pytest.approx(0.1)


def test_primary_against_literal_source_resampling_and_unequal_strata():
    counts = {"ruletaker": 4, "semtab": 14, "scitail": 3, "boolq": 9, "stints": 4}
    reps = 301
    rows = [r for c, n in counts.items() for r in sample(c, n)]
    result = analyze(reversed(rows), reps=reps)
    rng = np.random.default_rng(730109)
    deltas = []
    for c in sorted(counts):
        if c == "stints":
            break
        n = counts[c]
        draws = rng.multinomial(n, np.full(n, 1 / n), size=reps)
        if c == "boolq":
            continue
        indices = sorted(range(n), key=str)
        # Literal repeated rows, direct per-tie allocation on the replicated sample.
        net = np.array([1, -1, 2 / 3, -1 / 3])
        value = np.array([0.9, 0.3, 0.2, -0.4])
        risk = np.array([0.1, 0.9, 0.4, 0.2])
        task = []
        for d in np.vstack((np.ones(n, int), draws)):
            ids = np.repeat(indices, d) % 4

            def gain(scores, ids=ids, n=n, net=net):
                top = sorted(scores[ids], reverse=True)[int(np.ceil(n * 0.1) - 1)]
                observed = scores[ids]
                mass = (observed > top).astype(float)
                mass[observed == top] = (0.1 * n - sum(mass)) / sum(observed == top)
                return mass @ net[ids] / n

            task.append(gain(value) - gain(risk))
        deltas.append(task)
    dist = 100 * np.mean(deltas, axis=0)
    assert result["primary_pp"] == pytest.approx([dist[0], *np.percentile(dist[1:], [2.5, 97.5])])
    macro = result["macro"]["new"]["olmo"]
    assert macro["contrasts_pp"]["10"]["value_minus_risk"] == pytest.approx(result["primary_pp"])
    assert result["macro"]["new"]["equal_writers"]["contrasts_pp"]["10"][
        "value_minus_risk"
    ] == pytest.approx([0, 0, 0], abs=1e-12)
    t = macro["sensitivity_10_pp"]["targeting"]
    assert t["allocation"][0] + t["within"][0] == pytest.approx(dist[0])


def test_missing_writer_retains_full_denominator_and_cost():
    rows = sample()
    invalidate(rows[0], 0)
    result = analyze(rows, reps=10)["by_task"]["scitail"]["olmo"]
    assert result["valid"] == 3
    assert result["never"]["defer"] == 0.25
    assert result["never"]["calls"] == 3
    x = result["curves"]["value"]["10"]
    assert x["feature_s"] == pytest.approx(0.015)
    assert x["reviewed"] == pytest.approx(0.075)
    assert x["defer"] >= 0.25
    for r in rows:
        invalidate(r, 1)
    out = analyze(rows, reps=4)
    json.dumps(out, allow_nan=False)
    for w in ("olmo", "qwen"):
        d = out["by_task"]["scitail"][w]
        x = d["curves"]["risk"]["10"]
        assert x["accuracy"] is None and x["coverage"] == x["reviewed"] == 0
        assert x["calls"] == 3
        assert d["contrasts_pp"]["10"]["value_minus_risk"] == [0, 0, 0]
        assert d["cost_matched_pp"]["10"]["value_minus_risk"] is None


def test_no_future_inputs_or_costs_used_in_routing():
    rows = sample()
    first = analyze(rows, reps=30)
    for r in rows:
        invalidate(r, 4)
        if r["pred"]["risk"] > 0.8:
            for k in ("reads", "recovered"):
                r["cost"][k][0][0]["usd"] = 0.08
    changed = analyze(rows, reps=30)
    for w in ("olmo", "qwen"):
        a, b = [x["by_task"]["scitail"][w] for x in (first, changed)]
        assert a["contrasts_pp"] == b["contrasts_pp"]
        assert a["targeting"] == b["targeting"]
        assert a["cost_match"]["risk"]["usd"] != b["cost_match"]["risk"]["usd"]
        assert b["actions"]["sample6"]["value"]["100"]["defer"] == 1


def test_strata_components_and_worlds():
    by, _ = validate(sample("stints", 8))
    f, count = source_draws(by["stints"], np.random.default_rng(2), 70)
    assert count == 8
    assert np.all(f[:, ::3] == f[:, 1::3]) and np.all(f[:, ::3] == f[:, 2::3])
    assert np.all(f[:, :12].sum(1) == 12)
    rows = sample(n=8)
    a, b = rows[0]["group"], rows[1]["group"]
    r = analyze(rows, reps=20, links=[(a, "bridge"), ("bridge", b)])
    assert r["by_task"]["scitail"]["components"] == 7
    assert r["by_task"]["scitail"]["olmo"]["linked_pp"][0] == pytest.approx(
        r["by_task"]["scitail"]["olmo"]["contrasts_pp"]["10"]["value_minus_risk"][0]
    )
    with pytest.raises(ValueError, match="cross task"):
        analyze(rows + sample("semtab"), reps=2, links=[(a, sample("semtab")[0]["group"])])


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate",
        "unpaired",
        "missing_pred",
        "not_binary",
        "recovery",
        "negative",
        "confidence",
        "clock",
        "mismatch",
        "scope",
        "future",
        "recovery_cost",
        "missing",
        "unknown",
    ],
)
def test_reject_malformed_join(kind):
    rows = sample()
    r = rows[0]
    match kind:
        case "duplicate":
            rows += [r]
        case "unpaired":
            rows.pop()
        case "missing_pred":
            r["pred"] = None
        case "not_binary":
            r["reads"][0][0] = True
        case "recovery":
            r["recovered"][0][0] = 0
        case "negative":
            r["cost"]["drafts"][0]["input"] = -5
        case "confidence":
            r["confidence"] = float("nan")
        case "clock":
            r["feature_s"] = None
        case "mismatch":
            r["label"] = 0
        case "scope":
            r["pred"]["risk"] = 1.01
        case "future":
            invalidate(r, 0)
            r["pred"] = {"risk": 0.0, "value": 0.0}
        case "recovery_cost":
            rows[2]["cost"]["recovered"][2][0] = cost(7)
        case "missing":
            r["drafts"][5] = None
        case "unknown":
            r["pred"]["unregistered"] = 0.2
    with pytest.raises(ValueError):
        analyze(rows, reps=1)


def test_fractional_selection_against_direct_weighted_enumeration():
    rng = np.random.default_rng(391)
    for n in (1, 5, 31, 129):
        freq = rng.integers(0, 5, (53, n))
        scores = rng.choice([0.5, -0.5, 0.1, 0.3, np.nan], size=n)
        valid = rng.random(n) < 0.9
        values = rng.normal(size=n)
        sel = Rank(scores, valid).bind(freq)
        totals = sel.total(values)
        for j, rate in enumerate(RATES):
            weights = sel.weights(j)
            for i, mult in enumerate(freq):
                observed = np.repeat(scores[valid], mult[valid])
                observed = observed[np.isfinite(observed)]
                s = np.nan_to_num(scores, nan=np.median(observed) if len(observed) else 0.0)
                rem = np.sum(mult[valid]) * rate / 100
                desired = np.zeros(n)
                for level in sorted(set(s[valid]), reverse=True):
                    hit = (s == level) & valid
                    count = mult[hit].sum()
                    if count:
                        desired[hit] = min(rem / count, 1.0)
                        rem = max(0.0, rem - count)
                assert mult * weights[i] == pytest.approx(mult * desired)
                assert totals[i, j] == pytest.approx((mult * desired) @ values, abs=1e-11)


def test_all_grids_exhaustive():
    grid = np.array(list(product((-1, 0, 1), repeat=9)), int).reshape((-1, 3, 3))
    k = np.ones((*grid.shape, len(COLUMNS)))
    output = panel(grid, k)
    counts = np.zeros((len(grid), 3))
    for j, g in enumerate(grid):
        for a, b, c in permutations((0, 1, 2)):
            x, y, z = g[0, a], g[1, b], g[2, c]
            decision = 2 if min(x, y, z) < 0 else int(x + y + z < 2)
            counts[j, decision] += 1
    np.testing.assert_allclose(output.mass, counts / 6)
    assert np.all(output.work[:, LAT] == 1)


def test_all_writer_patterns_early_cost_and_beta_stop():
    assert not beta_stop(3, 0) and beta_stop(4, 0) and not beta_stop(4, 1)
    v = np.array(list(product((-1, 0, 1), repeat=6)))
    costs = np.ones((*v.shape, len(COLUMNS)))
    base = Arm(mass(v[:, :3]), stage(costs[:, :3]))
    split = (base.mass[:, 2] == 0) & (v[:, :3].min(1) != v[:, :3].max(1))
    acts = extra_actions(v, costs, base, split)
    for j, row in enumerate(v):
        expected = np.zeros(3)
        work = 0
        for tail in permutations(row[3:]):
            known = list(row[:3])
            for x in tail:
                if -1 in known or max(known.count(0), known.count(1)) >= 3:
                    break
                known.append(x)
                work += 1
            decision = 2 if -1 in known else int(known.count(1) < 3)
            expected[decision] += 1
        assert acts["stop5"].mass[j] == pytest.approx(expected / 6)
        assert acts["stop5"].work[j, 0] == pytest.approx(work / 6)
        if -1 not in row:
            assert acts["adasc"].work[j, 0] == (1 if len(set(row[:4])) == 1 else 3)
            assert acts["adasc"].mass[j] == pytest.approx(acts["sample6"].mass[j])
            assert acts["stop5"].mass[j] == pytest.approx(acts["sample5"].mass[j])
            if sum(row) != 3:
                assert acts["stop5"].mass[j] == pytest.approx(acts["sample6"].mass[j])


def test_nonuniform_cost_interpolation_and_truncation():
    c = np.array([[0.02, 0.06, 0.15, 0.25, 0.7, 1.2], [0.02, 0.06, 0.15, 0.25, 0.7, 0.9]])
    g = c * 0.5
    y, area = align(c, g, np.ones(2))
    assert y[0] == pytest.approx(np.array(RATES) / 200)
    assert np.isnan(y[1, -1]) and np.isnan(area[1])
    assert area[0] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="Nonmonotone"):
        align(c[:, ::-1], g, np.ones(2))


def test_raw_identity_and_missing_confidence():
    rows = sample()
    for r in rows:
        r["pred"].update(risk_same_penalty=1.3, value_raw=-1.3, panel_failure_raw=2.6)
        r["confidence"] = None
        r.pop("feature_wall_s")
    d = analyze(rows, reps=61)["by_task"]["scitail"]["olmo"]
    assert d["feature_wall_proxy"] == 4 and d["missing_confidence"] == 4
    assert d["curves"]["confidence"] == d["curves"]["random"]
    assert d["contrasts_pp"]["10"]["value_raw_minus_risk_same_penalty"] == [0, 0, 0]
    assert "value_raw" not in d["calibration"]
    rows[0]["pred"]["panel_failure_raw"] = 99.0
    with pytest.raises(ValueError, match="Raw prediction"):
        analyze(rows, reps=1)


def test_paired_point_cost_area_recovery_and_transition_cross_checks():
    rows = sample(n=13)
    for i, r in enumerate(rows):
        for k in ("reads", "recovered"):
            r["cost"][k][0][2]["usd"] *= i + 2
        if i % 5 == 0:
            invalidate(r, 2)
    cells = analyze(rows, reps=109)["by_task"]["scitail"]
    for d in (cells["qwen"], cells["olmo"]):
        for axis in ("value", "risk", "random", "confidence", "disagreement"):
            for rate, fields in d["curves"][axis].items():
                for key in ("correct", "wrong", "defer", "usd"):
                    assert d["absolute"][rate][axis + "_" + key][0] == pytest.approx(fields[key])
                static = d["cost_match"][axis]["usd"]["net"][rate]
                assert d["cost_matched_pp"][rate][axis][0] == pytest.approx(100 * static)
            mean = d["cost_match"][axis]["usd"]["mean_correct"]
            assert d["normalized_area_gain_pp"][axis][0] == pytest.approx(
                100 * (mean - d["never"]["correct"])
            )
        for section in ("panels", "panels_recovered"):
            assert len(d[section]) == 4
            for name, stats in d[section].items():
                metric = {
                    "review": "value_minus_risk",
                    "recovered": "recovered_value_minus_risk",
                }.get(name, name)
                delta = stats["value"]["correct"] - stats["risk"]["correct"]
                assert d["sensitivity_10_pp"]["fourth"][metric][0] == pytest.approx(100 * delta)
        for name in ("value", "risk"):
            q = d["curves"][name]["10"]
            for field, vals in d["operating_10"][name].items():
                if field in q and vals is not None:
                    assert vals[0] == pytest.approx(q[field])
            cal = d["calibration"][name]
            assert cal["assignment_squared_error"] >= cal["squared_error_of_means"] - 1e-12
            assert np.mean(np.subtract(*np.array(cal["deciles"]).T)) == pytest.approx(cal["bias"])


def test_zero_cost_unreachable_interpolation_and_sparse_denominators():
    rows = sample(n=3)
    for r in rows:
        for k in ("reads", "recovered"):
            for chain in r["cost"][k]:
                for leaf in chain:
                    leaf["usd"] = 0
    d = analyze(rows, reps=101)["by_task"]["scitail"]["olmo"]
    assert d["cost_matched_pp"]["10"]["value_minus_risk"] is None
    assert d["cost_match"]["risk"]["usd"]["mean_correct"] is None
    assert d["undefined_draws"]["split/value_minus_risk"] > 0
    assert d["sensitivity_10_pp"]["split"]["value_minus_risk"][1:] == [None, None]


def test_median_resampled_when_central_order_changes():
    scores = np.array([10.0, 7.0, 7.0, 5.0, np.nan, np.nan, -1.0])
    weights = np.array([[1, 1, 0, 1, 1, 1, 1], [1, 3, 1, 1, 1, 1, 0], [0, 0, 0, 0, 3, 1, 0]])
    p = Rank(scores, np.ones(7, bool)).bind(weights, [50]).weights(0)
    # First median is 6, second is 7, third has no finite confidence.
    assert (p * weights)[0] == pytest.approx([1, 1, 0, 0, 0.5, 0.5, 0])
    assert (p * weights)[1] == pytest.approx([1, 1.5, 0.5, 0, 0.5, 0.5, 0])
    assert (p * weights)[2] == pytest.approx([0, 0, 0, 0, 1.5, 0.5, 0])


def test_fixed_split_three_three_tie_and_failure_paths():
    rows = sample(n=4)
    # The first two draws agree. A tied bank favors that answer in two of three
    # choices for the omitted slot, unlike a fair coin among all six votes.
    for r in rows:
        r["drafts"] = [1, 1, 0, 0, 0, 1]
    d = analyze(rows, reps=5)["by_task"]["scitail"]["olmo"]["on_all_valid"]
    assert d["sample6"]["correct"] == d["adasc"]["correct"] == 0.5
    assert d["stop5"]["correct"] == d["sample5"]["correct"] == pytest.approx(2 / 3)
    for r in rows:
        invalidate(r, 3)
    d = analyze(rows, reps=5)["by_task"]["scitail"]["olmo"]["on_all_valid"]
    assert d["adasc"]["calls"] == 4 and d["adasc"]["defer"] == 1
    assert d["stop5"]["calls"] == pytest.approx(4 + 1 / 3)
    assert d["stop5"]["defer"] == pytest.approx(0.5)
