"""Invented inputs only. Independent hand arithmetic and literal group expansion."""

import json
from copy import deepcopy
from fractions import Fraction
from itertools import permutations, product
from math import nextafter
from random import Random

import numpy as np
import pytest

from studies.review_value import audit_routing as audit


def _cost(seconds, calls=1):
    return {
        "calls": calls,
        "input": 10 * calls,
        "output": 2 * calls,
        "cached": calls,
        "seconds": seconds,
        "usd": 0.001 * calls,
    }


def _row(i, writer="olmo", task="semtab"):
    # Six assignment outcomes for reference 1 are deferred, deferred, wrong,
    # correct, wrong, correct. In one deferred assignment both valid votes agree.
    invalid = i % 4 == 2
    drafts = [0, None if invalid else 0, int(i % 4 == 3), 1, 0, 1]
    reads = [[None, 1, 0, 1, 1, 1], [0, 1, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0]]
    seconds = [[9, 1, 1], [1, 8, 1], [1, 1, 7]]
    costs = {
        "drafts": [_cost(j) for j in (1, 2, 3, 40, 50, 60)],
        "reads": [[_cost(s, 2 if s == 9 else 1) for s in (*r, 70, 80, 90)] for r in seconds],
        "blind": [_cost(22) for _ in range(3)],
        "solo": _cost(77),
        "fourth": None,
        "fourth_recovered": None,
    }
    if invalid:
        for r, votes in enumerate(reads):
            votes[1] = None
            costs["reads"][r][1] = _cost(0, 0)
    group = i // 3 if task == "stints" else i
    pred = {"value": 0.1 if i % 2 else 0.8, "risk": 0.9 if i % 2 else 0.2}
    if writer == "qwen":
        pred["value"], pred["risk"] = pred["risk"], pred["value"]
    row = {
        "id": f"{task}_item_{i}",
        "group": f"{task}_source_{group}",
        "corpus": task,
        "family": str(group % 2),
        "label": 1 - i % 2,
        "writer": writer,
        "drafts": drafts,
        "reads": reads,
        "blind": [1, 0, 0],
        "solo": 0,
        "fourth": None,
        "fourth_recovered": None,
        "cost": costs,
        "pred": None if invalid else pred,
        "feature_s": 0 if invalid else 0.25,
        "feature_wall_s": 0 if invalid else 0.5,
    }
    for k, new in (
        ("reads", "recovered"),
        ("blind", "blind_recovered"),
        ("solo", "solo_recovered"),
    ):
        row[new] = deepcopy(row[k])
        costs[new] = deepcopy(costs[k])
    row["recovered"][0][0] = 1
    costs["recovered"][0][0] = _cost(11, 3)
    return row


def _suite():
    sizes = {"boolq": 4, "ruletaker": 3, "scitail": 9, "semtab": 5, "stints": 12, "tabfact": 8}
    return [_row(i, w, t) for t, n in sizes.items() for i in range(n) for w in ("qwen", "olmo")]


def test_full_denominator_assignments_missingness_and_billing():
    rows = [_row(i, w) for i in range(3) for w in audit.WRITERS]
    report = audit._recount(rows, 15)
    assert report["primary_pp"] is None  # Two of the three transfer tasks are absent.
    cell = report["by_task"]["semtab"]["olmo"]
    assert (cell["inputs"], cell["valid"], cell["complete"]) == (3, 2, 0)
    value = cell["curves"]["value"]["10"]
    risk = cell["curves"]["risk"]["10"]
    assert [value[k] for k in ("correct", "wrong", "defer")] == pytest.approx(
        [16 / 45, 13 / 45, 16 / 45]
    )
    assert [risk[k] for k in ("correct", "wrong", "defer")] == pytest.approx(
        [13 / 45, 16 / 45, 16 / 45]
    )
    assert (value["coverage"], value["accuracy"]) == pytest.approx([29 / 45, 16 / 29])
    assert value["reviewed"] == pytest.approx(1 / 15)
    assert value["unanimous_detected"] == pytest.approx(1 / 15)
    assert value["corrected"] == pytest.approx(1 / 45)
    assert risk["spoiled"] == pytest.approx(1 / 45)
    assert risk["unanimous_lost"] == pytest.approx(1 / 45)
    assert cell["contrasts_pp"]["10"]["value_minus_risk"][0] == pytest.approx(100 / 15)
    # The 3rd writer is invalid. It still incurs 3 attempts but no features.
    assert value["nominal"] == pytest.approx(3 + 3 / 15)
    assert value["calls"] == pytest.approx(3 + 10 / 45)
    assert value["tokens"] == pytest.approx(12 * value["calls"])
    assert value["cache_fraction"] == pytest.approx(0.1)
    assert value["seconds"] == pytest.approx(6 + 10 / 15)
    assert value["latency"] == pytest.approx(3 + 35 / 90 + 1 / 3)
    assert value["usd"] == pytest.approx(0.001 * value["calls"] + 0.00001754 / 6)
    assert cell["curves"]["random"]["10"]["feature_s"] == 0
    assert cell["targeting"]["expected_common"] == 0
    assert cell["targeting"]["contributing_groups"] == 2


def test_fill_limits_are_sharp_over_common_completions():
    rows = [_row(i, w) for i in range(3) for w in audit.WRITERS]
    values = []
    for a, b in product((0, 1), repeat=2):
        filled = deepcopy(rows)
        for r in filled:
            if r["writer"] == "olmo":
                r["reads"][0][0] = a if r["label"] else b
        curve = audit._recount(filled, 1)["by_task"]["semtab"]["olmo"]["curves"]
        values.append(curve["value"]["10"]["correct"] - curve["risk"]["10"]["correct"])
    original = audit._recount(rows, 1)["by_task"]["semtab"]["olmo"]
    assert original["targeting"]["fill_limits"] == pytest.approx([min(values), max(values)])
    assert max(values) > min(values)


def test_fractional_block_at_cutoff_and_adjacent_floats():
    cases = [audit._case(_row(0)) for _ in range(15)]
    for c, x in zip(cases, [1.0, 0.4, 0.4, nextafter(0.4, 0)] + [0] * 11, strict=True):
        c.scores["value"] = x
    ranks = audit._rank(cases, "value")
    assert audit._allocation(ranks, 15, 10) == [1, 0.25, 0.25, *([0] * 12)]
    assert audit._allocation(audit._rank(cases, "risk"), 15, 10) == [0.1] * 15


def test_permuting_slots_and_excluding_future_information():
    row = _row(0)
    original = audit._case(row)
    for order in permutations(range(3)):
        r = deepcopy(row)
        for data in (r, r["cost"]):
            for seq in [data["drafts"], *data["reads"]]:
                seq[:3] = [seq[j] for j in order]
                seq[3:] = [object()] * 3
            for name in ("recovered", "blind", "solo", "fourth"):
                data[name] = object()
        r["pred"]["future"] = object()
        assert audit._case(r) == original
    # A changed truth or review grid can change measured gain, never selection.
    row["label"] = 0
    row["reads"] = [[0] * 6 for _ in range(3)]
    assert audit._case(row).scores == original.scores
    assert audit._case(row).gain6 != original.gain6


def _literal_gain(cases, source, draws, axis, budget):
    expanded = [case for case, i in zip(cases, source, strict=True) for _ in range(draws[i])]
    valid = [case for case in expanded if case.scores]
    quota = Fraction(len(valid) * budget, 100)
    net = Fraction(0)
    for case in valid:
        higher = sum(c.scores[axis] > case.scores[axis] for c in valid)
        same = sum(c.scores[axis] == case.scores[axis] for c in valid)
        include = min(1, max(0, (quota - higher) / same))
        net += include * case.gain6
    return float(net / (6 * len(expanded)))


def test_all_three_source_draws_recompute_ranks_and_denominators():
    cases = [audit._case(_row(i)) for i in (0, 1, 3, 2, 2)]
    source = np.array([0, 0, 1, 2, 2])
    draws = np.array([np.bincount(x, minlength=3) for x in product(range(3), repeat=3)])
    denominators = draws[:, source].sum(1)
    for axis in audit.AXES:
        actual = audit._bootstrap(cases, source, draws, audit._rank(cases, axis), denominators)
        literal = [[_literal_gain(cases, source, d, axis, b) for b in audit.BUDGETS] for d in draws]
        np.testing.assert_allclose(actual, literal, atol=1e-14)


def test_natural_disagreement_rate_refit_includes_degenerate_draws():
    # One helpful unanimity, one harmful split, one invalid start. Each choice
    # of source multiplicities has a known contrast -a*b / ((a+b)*(a+b+c)).
    cases = [audit._case(_row(i)) for i in (0, 3, 2)]
    draws = np.array([[0, 0, 3], [1, 0, 2], [2, 1, 0], [1, 1, 1], [0, 3, 0]])
    result, _ = audit._writer(cases, [c.group for c in cases], draws)
    literal = [0, 0, -200 / 9, -100 / 6, 0]
    assert result["natural_pp"]["disagreement_minus_random"] == pytest.approx(
        [-100 / 6, *np.quantile(literal, [0.025, 0.975])]
    )
    assert result["rate_matched_random"]["reviewed"] == pytest.approx(1 / 3)


def test_paired_stratified_seed_macro_and_percentiles():
    rows = _suite()
    reps = 259  # Exercise several internal batches and a short final batch.
    replay = audit._recount(reversed(rows), reps)
    rng = np.random.default_rng(730109)
    macro = []
    for task in ("boolq", "ruletaker", "scitail", "semtab"):
        selected = sorted(
            (r for r in rows if r["corpus"] == task and r["writer"] == "olmo"),
            key=lambda r: r["group"],
        )
        cases = [audit._case(r) for r in selected]
        n = len(cases)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=reps)
        expected = np.asarray(
            [
                100
                * (
                    _literal_gain(cases, range(n), d, "value", 10)
                    - _literal_gain(cases, range(n), d, "risk", 10)
                )
                for d in [np.ones(n, int), *weights]
            ]
        )
        for w, sign in (("olmo", 1), ("qwen", -1)):
            actual = replay["by_task"][task][w]["contrasts_pp"]["10"]["value_minus_risk"]
            nominal = [sign * expected[0], *np.quantile(sign * expected[1:], [0.025, 0.975])]
            assert actual == pytest.approx(nominal)
        if task != "boolq":
            macro.append(expected)
    mean = np.mean(macro, axis=0)
    assert replay["primary_pp"] == pytest.approx([mean[0], *np.quantile(mean[1:], [0.025, 0.975])])
    strata = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 1}
    counts = audit._resample(np.random.default_rng(9), reps, list(strata), strata)
    assert np.all(counts[:, :2].sum(1) == 2)
    assert np.all(counts[:, 2:].sum(1) == 3)


def test_all_invalid_triples_are_deferred():
    rows = [_row(i, w) for i in (2, 6) for w in audit.WRITERS]
    result = audit._recount(rows, 3)["by_task"]["semtab"]["olmo"]
    for curve in result["curves"].values():
        for point in curve.values():
            assert point["accuracy"] is None
            assert point["reviewed"] == point["coverage"] == point["net"] == 0
            assert point["defer"] == 1
            assert point["calls"] == 3
    assert result["contrasts_pp"]["10"]["value_minus_risk"] == [0, 0, 0]


def test_monte_carlo_order_statistics_and_exact_tail_coverage():
    n = 10_000
    bands = audit._quantile_bands(np.arange(n, 0, -1))
    assert bands["lower"]["band_pp"] == bands["lower"]["ranks_one_based"] == [220, 282]
    assert bands["upper"]["band_pp"] == bands["upper"]["ranks_one_based"] == [9719, 9781]
    # Exact arithmetic for X ~ Binomial(10000, 1/40). Both P(X < 220)
    # and P(X >= 282) must be at most 1/40, with minimal rank padding.
    mass = 39**n
    total = mass
    cdf = {}
    for i in range(1, 282):
        mass = mass * (n - i + 1) // (39 * i)
        total += mass
        if i in (219, 220, 280, 281):
            cdf[i] = 40 * total
    assert cdf[219] < 40**n < cdf[220]
    assert cdf[280] < 39 * 40**n < cdf[281]
    assert audit._quantile_bands(np.zeros(100)) is None


@pytest.mark.parametrize(
    "fault", ["duplicate", "missing", "label", "pred", "nan", "invalid", "leak"]
)
def test_corrupt_inputs_are_rejected(fault):
    rows = [_row(i, w) for i in range(3) for w in audit.WRITERS]
    if fault == "duplicate":
        rows.append(rows[0])
    elif fault == "missing":
        rows.pop()
    elif fault == "label":
        rows[1]["label"] = 0
    elif fault == "pred":
        rows[1]["pred"] = None
    elif fault == "nan":
        rows[0]["pred"]["value"] = float("nan")
    elif fault == "invalid":
        rows[-1]["pred"] = rows[1]["pred"]
    elif fault == "leak":
        rows += [_row(0, "olmo", "scitail") | {"group": rows[0]["group"]}]
    with pytest.raises(ValueError):
        audit._recount(rows, 3)


def test_replay_is_aggregate_and_detects_mutated_intervals_and_costs():
    rows = _suite()
    production = json.loads(json.dumps(audit._recount(rows, 19), allow_nan=False))
    result = audit.audit(reversed(rows), production, reps=19)
    assert result["max_abs_difference"] == 0
    text = json.dumps(result, allow_nan=False)
    assert "_item_" not in text and "_source_" not in text
    production["primary_pp"][2] += 0.1
    with pytest.raises(ValueError, match="primary_pp"):
        audit.audit(rows, production, reps=19)
    production["primary_pp"] = result["primary_pp"]
    production["by_task"]["stints"]["qwen"]["curves"]["value"]["10"]["usd"] += 0.0001
    with pytest.raises(ValueError, match="usd"):
        audit.audit(rows, production, reps=19)


def test_public_production_interface_on_invented_join():
    from studies.review_value.evaluation import analyze

    rng = Random(31691)
    rows = _suite()
    for row in rows:
        if row["pred"] is None:
            continue
        row["pred"] = {
            "value": rng.choice([-0.3, 0, 0.1, 0.1, 0.5]),
            "risk": rng.choice([0, 0.5, 0.5, 1]),
        }
        row["drafts"] = rng.choices([0, 1], k=6)
        row["feature_s"] = rng.random()
        if rng.random() < 0.4:
            row.pop("feature_wall_s")
        row["reads"] = [rng.choices([0, 1, 0, 1, None], k=6) for _ in range(3)]
        row["cost"]["reads"] = [
            [_cost(rng.random(), 2 if v is None else 1) for v in reader] for reader in row["reads"]
        ]
        row["recovered"] = deepcopy(row["reads"])
        row["cost"]["recovered"] = deepcopy(row["cost"]["reads"])
    production = analyze(rows, reps=271)
    rng.shuffle(rows)
    report = audit.audit(rows, production, reps=271)
    assert report["max_abs_difference"] < 1e-10
    assert report["checks"] > 11_000


def test_predictor_feature_boundary_on_invented_triples():
    from studies.review_value.predictor.features import describe

    row = {
        "task": "Read both lines.\n\nTwo kites are blue.\nQuestion: Is one kite red?",
        "texts": [
            "Both are blue.\nVERDICT NO",
            "Neither is red.\nVERDICT NO",
            "Could be.\nVERDICT YES",
        ],
        "drafts": [0, 0, 1],
    }
    features, tokens = describe(row)
    assert all("verdict" not in t for t in tokens)
    for order in permutations(range(3)):
        other = {"task": row["task"]}
        for k in ("texts", "drafts"):
            other[k] = [row[k][j] for j in order]
        assert describe(other) == (features, tokens)
    for key in ("label", "writer", "id", "corpus", "reads", "confidence", "group"):
        with pytest.raises(ValueError):
            describe({**row, key: 0})
    for key in ("texts", "drafts"):
        with pytest.raises(ValueError):
            describe({**row, key: row[key] * 2})
