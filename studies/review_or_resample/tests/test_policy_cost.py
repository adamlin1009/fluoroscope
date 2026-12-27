"""Invented requests only. The scalar recount does not use production policy helpers."""

import json
from collections import defaultdict
from copy import deepcopy
from itertools import combinations, permutations, product
from math import fsum

import numpy as np
import pytest

from studies.review_or_resample import policy_cost as pc

MODELS = ("llama", "gemma", "mistral")
WRITERS = ("qwen", "olmo")


def price(k, calls=1):
    return {
        "calls": calls,
        "input": (41 + k * 3) * calls,
        "output": (k % 7 + 1) * calls,
        "cached": (k % 13) * calls,
        "seconds": ((k * 17) % 31 + 3) * calls / 8,
        "usd": (k + 1) * calls * 1e-5,
    }


def synthetic(
    i, w, votes, *, corpus="tabfact", group=None, selected=False, failures=False, offset=0
):
    index = f"{corpus}-sample-{i}"
    r = {
        "id": index,
        "group": group or index,
        "corpus": corpus,
        "writer": w,
        "drafts": list(votes),
        "cost": {},
    }
    c = r["cost"]
    c["drafts"] = [price(j + 1 + offset, 1 + int(v is None)) for j, v in enumerate(votes)]

    def response(k, skip=False):
        if skip:
            return None, None, price(0, 0), price(0, 0)
        if failures and k % 3 == 0:
            return None, int(k % 2), price(k, 2), price(k, 3)
        return 1, 1, price(k, 1 + k % 2), price(k, 1 + k % 2)

    def fill(a, b, values):
        r[a], r[b], c[a], c[b] = values

    def stack(lines):
        return [list(s) for s in zip(*lines, strict=True)]

    fill("blind", "blind_recovered", stack([response(10 + j) for j in range(3)]))
    fill("solo", "solo_recovered", response(15))
    readers = [
        stack([response(20 + j * 6 + k + offset, v is None) for k, v in enumerate(votes)])
        for j in range(4)
    ]
    fill("reads", "recovered", stack(readers[:3]))
    fill("fourth", "fourth_recovered", readers[3] if selected else (None,) * 4)
    return r


def pair(i, v, **kw):
    return [synthetic(i, m, v, **kw) for m in WRITERS]


def two(v, **kw):
    return pair("a", v, **kw) + pair("b", v, **kw)


def scalar(r, first=False, recovered=False, panel=(0, 1, 2)):
    """Enumerate actual call paths, including every iid route. No reference labels."""
    a = r["cost"]
    w = r["drafts"]
    suffix = "_recovered" if recovered else ""
    d = a["drafts"]
    b = [*a["blind" + suffix], a["solo" + suffix]]
    base = [*a["blind"], a["solo"]]
    x = [*a["recovered" if recovered else "reads"], a["fourth" + suffix]]
    raw = [*a["reads"], a["fourth"]]
    ledgers = defaultdict(list)

    def buy(policy, *waves):
        chains = [call for stage in waves for call, _ in stage]
        assert all(c["calls"] > 0 for c in chains)
        diff = sum(c["calls"] - original["calls"] for s in waves for c, original in s)
        record = {
            "requests": len(chains),
            "seconds": sum(c["seconds"] for c in chains),
            "recovery_calls": diff,
            "latency": sum(max((c["seconds"] for c, _ in s), default=0.0) for s in waves),
        }
        for field in ("input", "output", "cached", "calls", "usd"):
            record[field] = sum(c[field] for c in chains)
        ledgers[policy].append(record)

    def choose(t):
        return [(d[j], d[j]) for j in t]

    def route(assignment):
        if any(w[j] is None for j in assignment):
            return []
        return [(x[reader][j], raw[reader][j]) for reader, j in zip(panel, assignment, strict=True)]

    unaided = [(b[j], base[j]) for j in panel]
    expert = [(b[3], base[3])]
    buy("expert_alone", expert)
    buy("panel_alone", unaided)
    for j, reader in enumerate(MODELS):
        buy(reader + "_alone", [(b[j], base[j])])
    for j in range(6):
        buy(f"slot{j + 1}", choose([j]))

    for t in combinations(range(3 if first else 6), 3):
        votes = [w[j] for j in t]
        valid = None not in votes
        split = valid and len(set(votes)) > 1
        initial = choose(t)
        buy("writer3", initial)
        buy("fresh_panel", initial, unaided if split else [])
        buy("one_expert", initial, expert if split else [])
        for j, reader in enumerate(MODELS):
            buy("fresh_" + reader, initial, [(b[j], base[j])] if split else [])
        for j in t:
            buy("writer1", choose([j]))
            shared = route([j] * 3)
            buy("always_shared", choose([j]), shared)
            buy("shared_valid", initial, shared if valid else [])
        for cols in product(t, repeat=3):
            buy("iid", initial, route(cols))
            buy("iid_valid", initial, route(cols) if valid else [])
        for perm in permutations(t):
            buy("review", initial, route(perm) if split else [])
            buy("always_review", initial, route(perm))
        for order in permutations([j for j in range(6) if j not in t]):
            buy("sample6", initial, choose(order) if split else [])
            buy("sample5", initial, choose(order[:2]) if split else [])
            so_far = votes.copy()
            next_stages = []
            for j in order:
                if None in so_far or max(so_far.count(0), so_far.count(1)) >= 3:
                    break
                next_stages.append(choose([j]))
                so_far.append(w[j])
            buy("stop5", initial, *next_stages)

    result = {}
    for name, records in ledgers.items():
        out = {k: fsum(p[k] for p in records) / len(records) for k in records[0]}
        out["retries"] = out["calls"] - out["requests"]
        out["tokens"] = out["input"] + out["output"]
        out["uncached_input"] = out["input"] - out["cached"]
        out["cache_fraction"] = out["cached"] / out["input"]
        result[name] = out
    return result


def compare(actual, expected):
    assert set(actual) == {*expected, "random"}
    for name in expected:
        assert actual[name] == pytest.approx(expected[name], rel=1e-11, abs=1e-12), name


@pytest.mark.parametrize(
    "votes",
    [
        [1, 0, 1, 0, 1, 0],
        [1, 1, 1, 0, 1, 0],
        [1, 0, None, 1, 0, None],
        [0, 1, 0, None, None, None],
        [None] * 6,
    ],
)
def test_all_routes_match_independent_ledger(votes):
    rows = two(votes, failures=True, selected=True)
    report = pc.run(rows, reps=9)["by_task"]["tabfact"]["writers"]["equal_writers"]
    for first, recovered in product((True, False), repeat=2):
        key = (
            ("first3" if first else "all20")
            if not recovered
            else ("first3_recovered" if first else "recovered")
        )
        compare(report[key]["policies"], scalar(rows[0], first, recovered))
    for j, name in enumerate(MODELS):
        panel = list(range(3))
        panel[j] = 3
        q = report["panels"]["replace_" + name]
        compare(q["all20"]["policies"], scalar(rows[0], panel=panel))
        compare(q["recovered"]["policies"], scalar(rows[0], recovered=True, panel=panel))


def test_every_ternary_bank_and_complement_order():
    # Direct stopping simulation for all 729 patterns and all 720 draw orders.
    rows = [synthetic(i, "qwen", w) for i, w in enumerate(product((None, 0, 1), repeat=6))]
    plan = pc._plans(pc._bank(rows), False)[0]
    requests = pc.WORK.index("requests")
    calls = pc.WORK.index("calls")
    expected = []
    for r in rows:
        count = actual = 0
        for order in permutations(r["drafts"]):
            size = 3
            while (
                None not in order[:size] and max(order[:size].count(0), order[:size].count(1)) < 3
            ):
                size += 1
            count += size
            actual += size + order[:size].count(None)
        expected.append([count / 720, actual / 720])
    np.testing.assert_allclose(plan["stop5"].mean(1)[:, [requests, calls]], expected)
    np.testing.assert_allclose(plan["review"][..., requests], plan["sample6"][..., requests])
    np.testing.assert_allclose(plan["review"][..., requests], plan["fresh_panel"][..., requests])


def test_ordered_stop_is_not_a_two_request_wave():
    rows = two([1, 1, 0, 0, 0, 0])
    c = pc.run(rows, reps=3)["by_task"]["tabfact"]["writers"]["qwen"]["first3"]["policies"]
    assert c["stop5"]["requests"] == c["sample5"]["requests"] == 5
    assert c["stop5"]["latency"] > c["sample5"]["latency"]
    assert c["stop5"]["seconds"] == c["sample5"]["seconds"]
    assert c["sample6"]["requests"] == c["review"]["requests"] == 6


def test_missing_writer_retains_partial_placements_but_stops_gates():
    rows = two([1, 0, None, 1, 1, 1])
    f = pc.run(rows, reps=10)["by_task"]["tabfact"]["writers"]["olmo"]["first3"]
    c = f["policies"]
    for p in ("writer3", "review", "always_review", "shared_valid", "iid_valid", "random"):
        assert c[p]["calls"] == 4 and c[p]["requests"] == 3
    assert c["always_shared"]["requests"] == 1 + 2
    assert c["iid"]["requests"] == pytest.approx(3 + 3 * (2 / 3) ** 3)
    assert f["matched_rate"] == 0
    for s in f["conditional"].values():
        assert s == {"mass": 0, "policies": None}


def test_conditional_branch_and_recovery_preserve_attempts_and_probability():
    rows = pair("x", [0] * 6) + pair("y", [1, 1, 0, 0, 0, 0], failures=True)
    rep = pc.run(rows, reps=11)["by_task"]["tabfact"]["writers"]["equal_writers"]
    natural = rep["first3"]
    recovered = rep["first3_recovered"]
    assert natural["conditional"]["complete"]["mass"] == 0.5
    assert recovered["conditional"]["complete"]["mass"] == 1
    assert recovered["conditional"]["fully_observed"]["mass"] == 1
    assert natural["policies"]["review"]["requests"] == 4.5
    assert natural["conditional"]["split"]["policies"]["review"]["requests"] == 6
    assert natural["conditional"]["split"]["policies"]["random"]["requests"] == 4.5
    assert natural["conditional"]["complete"]["policies"]["random"]["requests"] == 3
    assert recovered["conditional"]["complete"]["policies"]["random"]["requests"] == 4.5
    for name, v in recovered["policies"].items():
        base = natural["policies"][name]
        assert v["requests"] == base["requests"]
        assert v["calls"] - base["calls"] == pytest.approx(v["recovery_calls"])
        assert v["seconds"] >= base["seconds"]
        assert v["latency"] >= base["latency"]
        assert v["usd"] >= base["usd"]
    assert recovered["recovered_minus_natural"]["review"]["calls"][0] == pytest.approx(0.5)
    assert recovered["recovered_minus_natural"]["one_expert"]["calls"][0] == 0.5
    assert recovered["recovered_minus_natural"]["sample6"]["calls"] == [0, 0, 0]


def test_random_rate_refitted_inside_every_paired_draw():
    rows = []
    for i, v in enumerate([[1, 0, 0], [1, 1, 1], [None, 1, 1], [1, 0, 0]]):
        rows.extend(pair(i, [*v, 1, 0, 0], offset=73 * i))
    rng = np.random.default_rng(42)
    draws = rng.multinomial(4, [0.25] * 4, size=500)
    expected = []
    for count in np.vstack(([1] * 4, draws)):
        nvalid = sum(count[j] for j in (0, 1, 3))
        rate = (count[0] + count[3]) / nvalid if nvalid else 0
        total = 0
        for j in (0, 1, 3):
            # Exact randomization over three columns per reader.
            work = (
                sum(
                    c["input"] + c["output"]
                    for reader in rows[2 * j]["cost"]["reads"]
                    for c in reader[:3]
                )
                / 3
            )
            total += count[j] * ((j != 1) - rate) * work
        expected.append(total / 4)
    report = pc.run(rows, reps=500, seed=42)["by_task"]["tabfact"]["writers"]["equal_writers"]
    r = report["first3"]
    target = [expected[0], *np.percentile(expected[1:], [2.5, 97.5])]
    np.testing.assert_allclose(r["review_minus"]["random"]["tokens"], target, atol=1e-10)
    np.testing.assert_allclose(r["review_minus"]["random"]["requests"], 0, atol=1e-12)
    assert r["matched_rate"] == pytest.approx(2 / 3)


def test_paired_writers_and_equal_task_not_input_weights():
    rows = []
    names = ("tabfact", "boolq", "semtab", "scitail", "ruletaker")
    for j, name in enumerate(names):
        for i in range(2 + j):
            for k, w in enumerate(WRITERS):
                # Anticorrelated individual triggers, constant mean trigger.
                v = [1, 0, 1] if j and (i + k) % 2 else [1, 1, 1]
                rows.append(synthetic(i, w, [*v, 1, 0, 0], corpus=name, selected=not i))
    for g in range(2):
        for i in range(3):
            rows.extend(pair(3 * g + i, [0] * 6, corpus="stints", group=f"synthetic-{g}"))
    out = pc.run(rows, reps=31)
    macro = out["macro"]
    assert macro["five_task"]["equal_writers"]["first3"]["absolute"]["review"][
        "requests"
    ] == pytest.approx([4.2] * 3)
    assert macro["new_three"]["equal_writers"]["first3"]["absolute"]["review"][
        "requests"
    ] == pytest.approx([4.5] * 3)
    assert macro["original_pair"]["equal_writers"]["first3"]["absolute"]["review"][
        "requests"
    ] == pytest.approx([3.75] * 3)
    assert out["by_task"]["stints"]["groups"] == 2
    assert out["by_task"]["stints"]["inputs"] == 6
    assert "panels" not in out["by_task"]["stints"]["writers"]["qwen"]
    assert out["by_task"]["scitail"]["fourth_groups"] == 1
    assert "tabfact-sample" not in json.dumps(out, allow_nan=False)
    assert out == pc.run(list(reversed(rows)), reps=31)


def test_paired_worlds_are_resampled_together():
    rows = []
    for g in range(3):
        for i in range(3):
            v = [1, 0, 0] if i == g else [0, 0, 0]
            rows.extend(pair(3 * g + i, [*v, 1, 1, 1], corpus="stints", group=f"g-{g}"))
    report = pc.run(rows, reps=257)["by_task"]["stints"]["writers"]["qwen"]
    assert report["first3"]["absolute"]["review"]["requests"] == [4, 4, 4]


def test_panel_subset_and_cache_fraction_are_weighted_correctly():
    rows = pair(0, [1] * 6, selected=True) + pair(1, [0, 1, 1] * 2, offset=1500)
    out = pc.run(rows, reps=5)["by_task"]["tabfact"]["writers"]["qwen"]
    assert out["panels"]["base"]["all20"]["trigger"] == 0
    assert out["all20"]["trigger"] > 0
    v = out["all20"]["policies"]["slot1"]
    t = [r["cost"]["drafts"][0] for r in rows]
    assert v["cache_fraction"] == sum(c["cached"] for c in t) / sum(c["input"] for c in t)
    assert v["cache_fraction"] != pytest.approx(np.mean([c["cached"] / c["input"] for c in t]))


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("calls", True),
        ("calls", 0),
        ("calls", 1.1),
        ("input", -1),
        ("output", -2),
        ("cached", 1e6),
        ("cached", 123456789),
        ("seconds", float("nan")),
        ("seconds", -0.5),
        ("usd", float("inf")),
        ("usd", -0.01),
    ],
)
def test_bad_leaf_fails_closed(field, invalid):
    rows = two([0] * 6)
    rows[0]["cost"]["drafts"][0][field] = invalid
    with pytest.raises(ValueError):
        pc.run(rows, reps=1)


@pytest.mark.parametrize(
    "kind",
    [
        "skip",
        "phantom",
        "missing",
        "changed",
        "recovery",
        "increment",
        "short",
        "inconsistent",
        "duplicate",
        "absent",
        "unpaired",
        "unselected",
        "unknown",
        "cross",
    ],
)
def test_bad_cost_assignment_fails_closed(kind):
    rows = two([None, 1, 1, 1, 1, 1], failures=True)
    r = rows[0]
    if kind == "skip":
        r["cost"]["reads"][0][0] = price(2)
    elif kind == "phantom":
        r["recovered"][1][0] = 1
    elif kind == "missing":
        r["cost"]["reads"][0][1] = price(0, 0)
    elif kind == "changed":
        r["recovered"][0][2] = 0
    elif kind == "recovery":
        r["cost"]["recovered"][0][1] = r["cost"]["reads"][0][1]
    elif kind == "increment":
        r["cost"]["recovered"][0][1]["input"] = r["cost"]["reads"][0][1]["input"]
    elif kind == "short":
        r["cost"]["recovered"][1].pop()
    elif kind == "inconsistent":
        r["cost"]["blind"][0]["calls"] += 1
    elif kind == "duplicate":
        rows.append(deepcopy(r))
    elif kind == "absent":
        rows.pop()
    elif kind == "unpaired":
        r["group"] = "x"
    elif kind == "unselected":
        r["cost"]["fourth"] = [price(0, 0)] * 6
    elif kind == "unknown":
        r["writer"] = "third"
    elif kind == "cross":
        rows[-1]["corpus"] = "boolq"
    with pytest.raises(ValueError):
        pc.run(rows, reps=2)


def test_independent_audit_checks_reported_cells():
    rows = pair(0, [0, 1, 1, 0, None, 0], selected=True, failures=True)
    rows += pair(1, [None, 1, 1, 1, 1, 1], failures=True)
    rows += pair(2, [1, 1, 1, 1, 0, 1])
    report = pc.run(rows, reps=5)
    a = pc.audit(rows[::-1], report)
    assert a["rows"] == len(rows) and a["checked"] == 648
    assert a["max_absolute_error"] < 1e-10
    report["by_task"]["tabfact"]["writers"]["olmo"]["first3_recovered"]["policies"]["review"][
        "usd"
    ] += 0.00001
    with pytest.raises(ArithmeticError, match="Cost recount failed"):
        pc.audit(rows, report)


def test_replacement_complete_masks_only_require_deployed_calls():
    rows = two([1, 0, 1, 0, 0, 1], selected=True)
    for r in rows:
        r["blind"][1] = None
        r["blind_recovered"][1] = None
    panels = pc.run(rows, reps=3)["by_task"]["tabfact"]["writers"]["olmo"]["panels"]
    for name, panel in panels.items():
        full = panel["all20"]["conditional"]["fully_observed"]
        assert full["mass"] == int(name == "replace_gemma")


def test_failed_final_request_still_costs_work_and_does_not_complete_grid():
    rows = two([1, 0, 1, 0, 1, 0])
    for r in rows:
        r["reads"][1][2] = r["recovered"][1][2] = None
        r["cost"]["reads"][1][2] = price(29, 2)
        r["cost"]["recovered"][1][2] = price(29, 3)
    stats = pc.run(rows, reps=3)["by_task"]["tabfact"]["writers"]["qwen"]["first3_recovered"]
    assert stats["conditional"]["complete"]["mass"] == 0
    assert stats["policies"]["review"]["recovery_calls"] == pytest.approx(1 / 3)
    assert stats["policies"]["review"]["requests"] == 6
