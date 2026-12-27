"""Invented cases for the instruction-order supplement. No source or model access."""

import json
from itertools import groupby, permutations

import numpy as np
import pytest

from studies.review_value import perturbations as pt


def cost(usd=1, seconds=1, calls=1):
    return {
        "calls": calls,
        "input": calls * 12,
        "output": calls * 3,
        "cached": calls * 5,
        "seconds": seconds,
        "usd": usd,
    }


def case(i, t=(0, 0, 0), p=0, label=0, task="scitail", group=None, risk=0.5, value=0.1):
    # Invalid sentinels in slots three to five make accidental access fail.
    tail = [object()] * 3
    valid = None not in t
    return {
        "corpus": task,
        "writer": "olmo",
        "id": f"private-{task}-{i}",
        "group": f"source-{task}-{i if group is None else group}",
        "drafts": list(t) + tail,
        "reads": [[1 if v is not None else None for v in t] + tail for _ in range(3)],
        "perturbation": p,
        "cost": {
            "drafts": [cost(seconds=s) for s in (1, 2, 3)] + tail,
            "reads": [
                [cost(2, 4) if v is not None else cost(0, 0, 0) for v in t] + tail for _ in range(3)
            ],
            "perturbation": cost(5, 8, 2),
        },
        "label": label,
        "pred": {"risk": risk, "value": value} if valid else None,
        "feature_s": 0.4 if valid else 0,
        "feature_wall_s": 0.2 if valid else 0,
    }


def both(rows):
    return [dict(r, writer=w) for r in rows for w in ("qwen", "olmo")]


def test_observed_change_targeting_cost_and_quota():
    rows = [
        case(i, p=int(i == 0), label=int(i == 0), risk=int(i == 1), value=int(i == 0))
        for i in range(10)
    ]
    output = pt.analyze(both(rows), reps=50)
    assert output["joint_olmo"] is None
    assert output["probe_acquisition"]["nominal"] == 20
    assert output["probe_acquisition"]["calls"] == 40
    assert output["probe_acquisition"]["usd"] == 100
    report = output["by_task"]["scitail"]["olmo"]
    assert report["counts"]["flip"] == report["counts"]["dissent"] == 1
    assert report["paired"]["to_correct_pct"][0] == pytest.approx(10)
    assert report["all"] == report["unanimous"]
    policy = report["all"]["policy"]
    assert policy["flip"] == policy["dissent"]
    assert policy["flip"]["gain_pp"][0] == pytest.approx(10)
    assert policy["flip"]["nominal"][0] == pytest.approx(4.3)
    assert policy["flip"]["calls"][0] == pytest.approx(5.3)
    assert policy["flip"]["tokens"][0] == pytest.approx(5.3 * 15)
    assert policy["flip"]["cached"][0] == pytest.approx(5.3 * 5)
    assert policy["flip"]["retries"][0] == pytest.approx(1)
    assert policy["flip"]["usd"][0] == pytest.approx(8.6)
    assert policy["flip"]["latency"][0] == pytest.approx(8.4)
    assert policy["flip"]["seconds"][0] == pytest.approx(15.2)
    assert policy["flip"]["unanimous_error_recall_pct"][0] == pytest.approx(100)
    assert policy["flip"]["selected_writer_error_pct"][0] == pytest.approx(100)
    assert policy["risk"]["gain_pp"][0] == pytest.approx(-10)
    assert policy["value"]["usd"][0] == pytest.approx(3.6 + 0.4 * pt.CPU_PRICE)
    assert policy["value"]["latency"][0] == pytest.approx(3.6)
    assert policy["disagreement"]["gain_pp"][0] == pytest.approx(-8)
    assert policy["random"]["gain_pp"][0] == pytest.approx(-8)
    contrast = report["all"]["contrast"]
    assert contrast["flip_minus_random"]["gain_pp"][0] == pytest.approx(18)
    assert contrast["flip_minus_random"]["matched_gain_pp"][0] == pytest.approx(10 * 0.6 / 5.6 + 8)
    assert contrast["dissent_minus_risk"]["gain_pp"][0] == pytest.approx(20)
    assert contrast["flip_minus_value"]["gain_pp"][0] == pytest.approx(0)
    support = report["support"]["all"]
    assert support["flip_minus_value"]["different_route_weights"] == 0
    assert support["flip_minus_risk"]["positive_groups"] == 2
    assert support["flip_minus_risk"]["negative_groups"] == 0
    assert support["flip_minus_risk"]["gross_positive_pp"] == pytest.approx(20)
    assert support["flip_minus_risk"]["largest_abs_group_share"] == pytest.approx(0.5)
    assert report["strata"]["unanimous"]["dissents_minus_agrees"]["error_pp"][0] == pytest.approx(
        100
    )
    assert "private-" not in json.dumps(output, allow_nan=False)


def test_missing_new_verdict_does_not_replace_invalid_draft_or_get_free_review():
    rows = [
        case(0, (None, 1, 1), p=1, label=1),
        case(1, p=None, label=1),
        case(2, p=0, label=0),
    ]
    for r in rows:
        if r["drafts"][0] is not None:
            r["reads"][0][0] = None
    report = pt.analyze(both(rows), reps=50)["by_task"]["scitail"]["olmo"]
    assert report["counts"]["paired"] == 1
    assert report["counts"]["observed_valid"] == 1
    assert report["counts"]["missing_on_valid"] == 1
    flip = report["all"]["policy"]["flip"]
    assert flip["missing_reviewed_pct"][0] == pytest.approx(10 / 3)
    assert flip["reviewed_pct"][0] == pytest.approx(20 / 3)
    assert flip["nominal"][0] == pytest.approx(4.2)
    assert flip["additional_calls"][0] == pytest.approx(2.2)
    assert flip["defer_pct"][0] == pytest.approx(100 / 3 + 20 / 9)
    assert flip["corrected_pct"][0] == pytest.approx(20 / 9)
    assert flip["spoiled_pct"][0] == pytest.approx(20 / 9)
    assert flip["lost_pct"][0] == pytest.approx(10 / 9)
    assert flip["gain_pp"][0] == pytest.approx(-10 / 9)
    assert report["unanimous"]["policy"]["flip"]["reviewed_pct"][0] == pytest.approx(10)
    assert report["paired"]["changed_pct"] == [0, None, None]
    assert report["undefined_draws"]["paired/changed_pct"] > 0


def test_minority_changes_flip_ranking_and_restricting_to_unanimous_refits_quota():
    rows = [
        case(0, (1, 0, 0), p=0, label=1),  # flip, agrees with majority
        case(1, (1, 0, 0), p=1, label=0),  # unchanged, dissents
        case(2, (0, 1, 0), p=0, label=1),
        case(3, p=1, label=1),
    ]
    report = pt.analyze(both(rows), reps=10)["by_task"]["scitail"]["olmo"]
    assert report["paired"]["ordinary_on_observed_valid_pct"][0] == pytest.approx(62.5)
    assert report["paired"]["flip_minus_ordinary_pp"][0] == pytest.approx(-12.5)
    assert report["all"]["policy"]["flip"]["gain_pp"][0] == pytest.approx(10)
    assert report["all"]["policy"]["dissent"]["gain_pp"][0] == pytest.approx(0)
    delta = report["all"]["contrast"]["flip_minus_dissent"]
    assert delta["split_slot0_minority_net_pp"][0] == pytest.approx(10)
    assert delta["unanimous_net_pp"][0] == pytest.approx(0)
    assert report["all"]["policy"]["flip"]["unanimous_reviewed_pct"][0] == pytest.approx(5)
    assert report["unanimous"]["policy"]["flip"]["reviewed_pct"][0] == pytest.approx(10)
    assert report["unanimous"]["policy"]["flip"] == report["unanimous"]["policy"]["dissent"]


def _scalar(rows, axis):
    # Independent expansion of source multiplicities and fractional tie blocks.
    eligible = []
    for r in rows:
        t = r["drafts"][:3]
        if None in t:
            continue
        majority = int(sum(t) >= 2)
        p = r["perturbation"]
        if axis in ("risk", "value"):
            score = r["pred"][axis]
        else:
            score = int(p is not None and p != (t[0] if axis == "flip" else majority))
        hits = 0
        for order in permutations(range(3)):
            votes = [r["reads"][j][s] for j, s in enumerate(order)]
            hits += None not in votes and votes.count(r["label"]) >= 2
        eligible.append((score, hits / 6 - int(majority == r["label"])))
    remaining = len(eligible) / 10
    net = 0
    for _, block in groupby(sorted(eligible, reverse=True), lambda x: x[0]):
        values = [gain for _, gain in block]
        size = min(remaining, len(values))
        net += size * sum(values) / len(values)
        remaining -= size
    return 100 * net / len(rows)


def test_paired_source_bootstrap_and_equal_transfer_weights():
    rng = np.random.default_rng(25)
    rows = []
    for task, n in zip(("ruletaker", "scitail", "semtab"), (4, 9, 17), strict=True):
        for i in range(n):
            t = tuple(int(v) for v in rng.integers(0, 2, size=3))
            r = case(i, t, i % 2, int(i % 3 == 0), task, i // 2, (i % 3) / 2, 0.6)
            if i % 4 == 0:
                r["reads"][1][0] = None
            if i % 5 == 0:
                r["reads"][1][1] = 0
                r["reads"][2][2] = 0
            rows.append(r)
    reps = 209
    all_rows = both(rows)
    for r in all_rows:
        if r["writer"] == "qwen":
            r["perturbation"] = None
    out = pt.analyze(all_rows, reps=reps, seed=912)
    assert out == pt.analyze(reversed(all_rows), reps=reps, seed=912)
    rng = np.random.default_rng(912)
    macro = np.zeros(reps + 1)
    for task in sorted({r["corpus"] for r in rows}):
        subset = [r for r in rows if r["corpus"] == task]
        groups = sorted({r["group"] for r in subset})
        n = len(groups)
        freq = rng.multinomial(n, np.full(n, 1 / n), size=reps)
        draws = np.vstack((np.ones(n, int), freq))
        gain = []
        for count in draws:
            draw = [r for r in subset for _ in range(count[groups.index(r["group"])])]
            gain.append(_scalar(draw, "flip") - _scalar(draw, "risk"))
        macro += np.asarray(gain) / 3
        interval = out["by_task"][task]["olmo"]["all"]["contrast"]["flip_minus_risk"]["gain_pp"]
        assert interval == pytest.approx([gain[0], *np.quantile(gain[1:], [0.025, 0.975])])
    joint = out["joint_olmo"]["all"]["contrast"]["flip_minus_risk"]["gain_pp"]
    assert joint == pytest.approx([macro[0], *np.quantile(macro[1:], [0.025, 0.975])])


def test_empty_eligibility_and_no_unanimous_support():
    rows = both([case(i, (1, None, 1), p=None) for i in range(3)])
    out = pt.analyze(rows, reps=8)
    report = out["by_task"]["scitail"]["olmo"]
    assert report["all"]["policy"]["flip"]["gain_pp"] == [0, 0, 0]
    assert report["all"]["policy"]["flip"]["defer_pct"][0] == pytest.approx(100)
    assert report["all"]["policy"]["dissent"]["nominal"][0] == pytest.approx(4)
    assert report["all"]["policy"]["dissent"]["selected_writer_error_pct"] is None
    assert report["unanimous"]["policy"]["flip"]["gain_pp"] is None
    assert report["paired"]["changed_pct"] is None
    json.dumps(out, allow_nan=False)


def test_exact_binary_budget_with_multiplicities():
    frequencies = np.array([[1, 9], [2, 2], [1, 17], [0, 19], [0, 0]], dtype=float)
    selected = pt._binary_weights(frequencies, np.array([True, False]))
    np.testing.assert_array_equal(selected[0], [1, 0])
    assert selected[1, 0] == pytest.approx(0.2)
    assert selected[2, 1] == pytest.approx(0.8 / 17)
    np.testing.assert_allclose((frequencies * selected).sum(axis=1), frequencies.sum(axis=1) / 10)


def test_synthetic_worlds_keep_family_and_source_together():
    # Each family contains one group of three siblings. All resamples must be identical.
    rows = []
    for i in range(6):
        r = case(i, p=int(i < 4), label=int(i < 3), task="stints", group=i // 3)
        r["family"] = f"family{i // 3}"
        rows.append(r)
    report = pt.analyze(both(rows), reps=50)
    assert report["joint_olmo"] is None
    cell = report["by_task"]["stints"]["olmo"]
    assert cell["counts"]["groups"] == 2
    assert cell["all"]["policy"]["flip"]["gain_pp"] == pytest.approx([5, 5, 5])
    gross = cell["support"]["all"]["flip_minus_never"]
    assert gross["positive_groups"] == gross["negative_groups"] == 1
    assert gross["gross_positive_pp"] == pytest.approx(7.5)
    assert gross["gross_negative_pp"] == pytest.approx(-2.5)
    assert gross["largest_abs_group_share"] == pytest.approx(0.75)


@pytest.mark.parametrize("defect", ("invalid_bit", "invalid_cost", "unpaired", "duplicate", "risk"))
def test_integrity_stops(defect):
    rows = both([case(i) for i in range(3)])
    if defect == "invalid_bit":
        rows[0]["perturbation"] = True
    elif defect == "invalid_cost":
        rows[0]["cost"]["perturbation"]["calls"] = 0
    elif defect == "unpaired":
        rows.pop()
    elif defect == "duplicate":
        rows.append(rows[0])
    else:
        rows[0]["pred"]["risk"] = 1.1
    with pytest.raises(ValueError):
        pt.analyze(rows, reps=5)
