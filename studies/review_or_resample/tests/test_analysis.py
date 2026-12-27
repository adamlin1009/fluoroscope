"""Production statistics on invented inputs only. No access to study banks."""

import json
from copy import deepcopy
from itertools import combinations, permutations, product

import numpy as np
import pytest

from studies.review_or_resample import analysis as a
from studies.review_or_resample.reference import six_draw as ref


def rows(corpora=("boolq",), n=4, extended=False, seed=907):
    rng = np.random.default_rng(seed)

    def vote(p=0.06):
        return None if rng.random() < p else int(rng.integers(2))

    def recover(v):
        return v if v is not None else int(rng.integers(2))

    data = []
    for j, c in enumerate(corpora):
        for index in range(n + j):
            group = f"private-group-{c}-{index}"
            for world in range(3 if c == "stints" else 1):
                common = dict(
                    corpus=c,
                    id=f"{group}-item-{world}",
                    group=group,
                    label=world % 2,
                    blind=[vote() for _ in range(3)],
                    solo=vote(),
                )
                if extended:
                    common.update(
                        blind_recovered=list(map(recover, common["blind"])),
                        solo_recovered=recover(common["solo"]),
                    )
                for m in ref.WRITERS:
                    w = [vote() for _ in range(6)]
                    r = [[None if x is None else vote() for x in w] for _ in range(4)]
                    row = dict(common, writer=m, drafts=w, reads=r[:3])
                    if extended:
                        fixed = [
                            [
                                None if x is None else recover(y)
                                for x, y in zip(w, line, strict=True)
                            ]
                            for line in r
                        ]
                        row.update(
                            recovered=fixed[:3],
                            fourth=r[3] if index % 4 == 0 else None,
                            fourth_recovered=fixed[3] if index % 4 == 0 else None,
                        )
                    data.append(row)
    return data


def constant(w, reader=None, n=3):
    data = rows(n=n)
    for r in data:
        v = w if reader is None else [None if x is None else reader for x in w]
        r.update(
            label=1, drafts=list(w), reads=[list(v) for _ in range(3)], blind=[1, 0, 1], solo=1
        )
    return data


def result(data, mode="all20", **kwargs):
    out = a.run(data, reps=29, **kwargs)
    return out["by_task"]["boolq"]["writers"]["qwen"][mode]


def test_paired_percentiles_equal_reference_and_macro_excludes_stints():
    observed = rows((*ref.PUBLIC, "stints"), n=6)
    actual = a.run(observed, reps=311)
    expected = ref.run(observed, reps=311)
    assert actual["extended_schema"] is False
    assert actual["by_task"]["stints"]["inputs"] == 3 * actual["by_task"]["stints"]["groups"]
    for c, block in expected["by_task"].items():
        for m, target in block["writers"].items():
            f = actual["by_task"][c]["writers"][m]["all20"]
            for k, v in target["review_minus_pp"].items():
                np.testing.assert_allclose(f["review_minus"][k]["correct"], v, rtol=0, atol=1e-10)
            for k, v in target["correct_wrong_defer"].items():
                points = [f["policies"][k][metric][0] for metric in ("correct", "wrong", "defer")]
                np.testing.assert_allclose(points, 100 * np.array(v), atol=1e-10)
            for k, v in target["rates"].items():
                scale = 1 if k == "stop5_calls" else 100
                assert f["rates"][k][0] == pytest.approx(scale * v, abs=1e-10)
    for k, targets in expected["five_task_review_minus_pp"].items():
        for m, val in targets.items():
            got = actual["suites"]["five_task"][m]["all20"]["review_minus"][k]["correct"]
            np.testing.assert_allclose(got, val, rtol=0, atol=1e-10)
    macro = actual["suites"]["five_task"]["equal_writers"]["all20"]
    assert (
        actual["primary"]["review_minus_sample6_pp"]["equal_writers"]
        == macro["review_minus"]["sample6"]["correct"]
    )
    for c in ref.PUBLIC:
        names = actual["suite_members"]["without_" + c]
        assert set(names) == set(ref.PUBLIC) - {c}
    assert actual["suite_members"]["original_pair"] == list(ref.PUBLIC[:2])
    assert actual["suite_members"]["new_three"] == list(ref.PUBLIC[2:])
    assert "private-group" not in json.dumps(actual, allow_nan=False)


def test_row_order_links_and_json_outputs():
    data = rows(("boolq", "stints"), extended=True)
    links = [(data[0]["group"], "unseen-group"), ("unseen-group", data[2]["group"])]
    out = a.run(data, links=links, reps=41)
    assert out == a.run(reversed(data), links=links[::-1], reps=41)
    assert "primary" not in out and "notice" in out
    assert "private-group" not in json.dumps(out, allow_nan=False)
    tab = out["by_task"]["boolq"]
    assert tab["linked_components"] == tab["groups"] - 1
    for writer in tab["writers"].values():
        assert (
            writer["all20"]["review_minus"]["sample6"]["correct"][0]
            == writer["linked"]["review_minus"]["sample6"]["correct"][0]
        )
        assert set(writer["panels"]) == set(a.PANELS)
        assert set(writer["panels_recovered"]) == set(a.PANELS)
        assert writer["panels"]["base"]["counts"]["sources"] == tab["panel_groups"] == 1
    with pytest.raises(ValueError, match="cross corpus"):
        a.run(data, links=[(data[0]["group"], data[-1]["group"])], reps=10)
    with pytest.raises(ValueError, match="pairs"):
        a.run(data, links=[["a", "b", "c"]], reps=10)


def test_linked_components_keep_their_sizes_in_each_ratio():
    data = constant([1, 1, 1, 1, 0, 0], reader=1, n=5)
    for row in data[-4:]:
        row["reads"] = [[0] * 6 for _ in range(3)]
    # The first three sources form one connected component, the last two another.
    ids = [row["group"] for row in data[::2]]
    links = [(ids[0], ids[1]), (ids[1], ids[2]), (ids[3], ids[4])]
    out = a.run(data, reps=311, links=links)
    vals = out["by_task"]["boolq"]["writers"]["equal_writers"]["linked"]
    assert vals["review_minus"]["sample6"]["correct"] == [-32, -80, 0]


def test_first_three_stopping_and_missing_eligibility():
    tie = result(constant([1, 1, 0, 1, 0, 0]), "first3")
    assert tie["policies"]["sample6"]["correct"][0] == 50
    for name in ("sample5", "stop5"):
        assert tie["policies"][name]["correct"][0] == pytest.approx(200 / 3)
    assert tie["rates"]["stop5_calls"][0] == pytest.approx(14 / 3)
    fail = result(constant([1, 1, 0, 1, None, None]), "first3")
    assert fail["policies"]["stop5"]["correct"][0] == pytest.approx(100 / 3)
    assert fail["policies"]["sample6"]["defer"][0] == 100
    assert fail["policies"]["sample5"]["defer"][0] == 100
    invalid = result(constant([1, 1, None, 1, 0, 0]), "first3")
    for name in ("shared_valid", "iid_valid", "review", "random"):
        assert invalid["policies"][name]["defer"][0] == 100
    assert invalid["policies"]["always_shared"]["correct"][0] == pytest.approx(200 / 3)
    assert invalid["policies"]["iid"]["correct"][0] == pytest.approx(800 / 27)
    assert invalid["rates"]["conditional_rate"][0] == 0
    assert invalid["policies"]["review"]["conditional_accuracy"] == [None] * 3


def test_complement_and_copying_mechanisms():
    for ones in range(7):
        w = np.array([[1] * ones + [0] * (6 - ones)])
        score = a._score(w, np.repeat(w[:, None], 3, axis=1), np.zeros((1, 3)), np.ones(1))
        assert score["rate:switch"][0] == pytest.approx((0, 1, 0.4, 0, 0.4, 1, 0)[ones])
        assert score["rate:writer_term"][0] == pytest.approx((0, 0, -0.2, 0, 0.2, 0, 0)[ones])
        assert score["rate:own_minus_other"][0] == pytest.approx(0)
        assert score["mechanism:beyond_copy"][0] == pytest.approx(0)
    out = result(constant([1, 1, 1, 1, 0, 0], reader=1))
    assert out["complement"]["writer_term"][0] == 20
    assert out["complement"]["review_term"][0] == 0
    assert out["complement"]["own_minus_other"][0] == 20
    assert out["transitions"]["split"]["per_input"]["rescued"][0] == 20
    assert out["transitions"]["split"]["conditional"]["rescued"][0] == 25
    assert out["counts"]["sources_any_split"] == 3
    assert out["counts"]["split_starts"] == 48
    assert out["counts"]["split_assignments"] == 288


def test_missing_never_reweights_and_recovery_is_paired():
    data = constant([1, 1, 0, 1, 0, 0], reader=1, n=4)
    for r in data:
        r.update(
            recovered=deepcopy(r["reads"]),
            blind_recovered=r["blind"],
            solo_recovered=r["solo"],
            fourth=[0] * 6,
            fourth_recovered=[0] * 6,
        )
        r["reads"][0][0] = None
    out = a.run(data, reps=19)["by_task"]["boolq"]["writers"]["qwen"]
    orig = out["first3"]
    assert orig["policies"]["review"]["correct"][0] == pytest.approx(200 / 3)
    assert orig["policies"]["review"]["defer"][0] == pytest.approx(100 / 3)
    assert orig["counts"]["deferred_split_assignments"] == 8
    assert orig["complete"]["policies"]["review"]["correct"][0] is None
    fixed = out["first3_recovered"]
    for key in ("trigger", "valid", "writer_split"):
        assert fixed["rates"][key] == orig["rates"][key]
    assert fixed["policies"]["review"]["correct"][0] == 100
    assert fixed["change_from_natural"]["policies"]["review"]["correct"][0] == pytest.approx(
        100 / 3
    )
    assert fixed["change_from_natural"]["policies"]["review"]["wrong"][0] == 0
    assert orig["bounds"]["sample6"]["lower"][0] == 50
    assert orig["bounds"]["sample6"]["upper"][0] == 50
    assert orig["bounds"]["sample6_unanswered"]["lower"][0] == pytest.approx(100 / 6)
    assert orig["bounds"]["sample6_unanswered"]["upper"][0] == 50
    assert out["panels"]["base"]["policies"]["review"] == out["all20"]["policies"]["review"]
    assert (
        out["panels"]["replace_llama"]["change_from_base"]["policies"]["review"]["correct"][0] > 0
    )


def test_zero_trigger_undefined_ratios_withhold_interval():
    observed = constant([1] * 6, n=5)
    for r in observed[:2]:
        r["drafts"] = [1, 1, 0, 1, 1, 1]
    out = result(observed, "first3")
    assert out["split_conditional"]["review"] == [100, None, None]
    assert 0 < out["undefined_replicates"]["split_conditional/review"] < 29
    assert out["review_minus"]["writer3"]["correct"] == [0] * 3
    assert out["counts"]["contrasts"]["writer3"]["harm_only_lower97_5_pp"] < 0
    assert out["counts"]["contrasts"]["writer3"]["change_frequency_upper95_pct"] > 0


def test_first_three_independent_binary_completion_extrema():
    rng = np.random.default_rng(611)
    for m in (3, 6):
        for _ in range(20):
            valid = rng.random(m) < 0.8
            r = rng.integers(0, 2, (3, m))
            r[rng.random(r.shape) < 0.2] = -1
            r[:, ~valid] = -1
            free = (r < 0) & valid
            expected = []
            columns = list(combinations(range(m), 3))
            for values in product((0, 1), repeat=int(free.sum())):
                r[free] = values
                distributed = aligned = 0.0
                for t in columns:
                    if valid[list(t)].all():
                        distributed += (
                            sum(sum(r[j, x] for j, x in enumerate(p)) >= 2 for p in permutations(t))
                            / 6
                        )
                        aligned += np.mean(r[:, t].sum(0) >= 2)
                shared = (r.sum(0) >= 2).mean()
                expected.append(
                    [distributed / len(columns) - shared, (distributed - aligned) / len(columns)]
                )
            r[free] = -1
            out = a._assignment_extrema(tuple(valid), tuple(r.flat))
            exact = np.stack((np.min(expected, axis=0), np.max(expected, axis=0)), axis=1).ravel()
            np.testing.assert_allclose(out, exact, atol=1e-12)


def test_reject_invalid_rosters_and_recovery():
    base = rows(extended=True)
    errors = [
        [],
        base[:-1],
        base + [base[0]],
        [dict(base[0], label=True), *base[1:]],
        [dict(base[0], writer="wrong"), *base[1:]],
        [dict(base[0], solo=None), *base[1:]],
    ]
    for key in ("blind_recovered", "fourth", "recovered", "reads", "solo"):
        z = deepcopy(base)
        del z[0][key]
        errors.append(z)
    for key, val in (
        ("drafts", [None] * 6),
        ("reads", [[True] * 6] * 3),
        ("recovered", [[0] * 6] * 3),
        ("fourth_recovered", None),
    ):
        errors.append([dict(base[0], **{key: val}), *base[1:]])
    for invalid in errors:
        with pytest.raises(ValueError):
            a.run(invalid, reps=11)


def test_complete_conditioning_weights_exposure_and_refits_random():
    data = constant([1, 1, 0, 1, 0, 0], reader=1, n=4)
    for i, r in enumerate(data):
        if r["writer"] == "olmo":
            r.update(reads=[[0] * 6 for _ in range(3)])
            if i < 6:
                r["reads"][0][0] = None
            else:
                r["drafts"] = [1] * 6
    task = a.run(data, reps=41)["by_task"]["boolq"]["writers"]
    # Four complete Qwen split starts and one complete unanimous OLMo start.
    both = task["equal_writers"]["first3"]
    assert both["rates"]["complete"][0] == 62.5
    assert both["complete"]["trigger"][0] == 80
    assert both["complete"]["policies"]["always_review"]["correct"][0] == 80
    assert both["complete"]["policies"]["random"]["correct"][0] == 100
    assert task["olmo"]["first3"]["complete"]["trigger"][0] == 0
    assert both["policies"]["random"]["correct"][0] == 62.5


def test_missing_sample_fills_exhaust_all_admissible_binary_replacements():
    data = constant([1, 0, 1, 0, None, 0], reader=0)
    for row in data:
        row["reads"][0][0] = None
        row["reads"][1][0] = 1
        row["reads"][2][2] = None
        row["reads"][2][1] = 1
    out = result(data, "first3")
    values = {"sample6": [], "sample5": [], "stop5": [], "writer3": []}
    for extra, first, third in product((0, 1), repeat=3):
        w = np.array([[1, 0, 1, 0, extra, 0]])
        r = np.array([[[first, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 1, third, 0, 0, 0]]])
        v = a._score(w, r, np.ones((1, 3)), np.ones(1), first=True)
        for key, bucket in values.items():
            bucket.append((v["policy:review"][0, 0] - v["policy:" + key][0, 0]) * 100)
    for key, bucket in values.items():
        assert out["bounds"][key]["lower"][0] == pytest.approx(min(bucket))
        assert out["bounds"][key]["upper"][0] == pytest.approx(max(bucket))


def test_paired_recovery_does_not_confuse_new_errors_and_coverage():
    data = constant([0, 1, 0, 1, 0, 0], reader=0, n=4)
    for row in data:
        row.update(
            recovered=deepcopy(row["reads"]),
            blind_recovered=row["blind"],
            solo_recovered=1,
            fourth=None,
            fourth_recovered=None,
        )
        row["reads"][0][0] = None
    fixed = result(data, "first3_recovered")
    assert fixed["resolved_accuracy"]["review"] == [0] * 3
    change = fixed["change_from_natural"]["policies"]["review"]
    assert change["coverage"][0] == pytest.approx(100 / 3)
    assert change["wrong"][0] == pytest.approx(100 / 3)
    assert change["correct"][0] == 0


def test_blind_precision_determinism_equal_task_weight_and_shared_shocks():
    from studies.review_or_resample import precision

    sizes = {"boolq": 100, "stints": 800, "tabfact": 400}
    hist = {m: [0, 0, 1, 0, 0, 0, 0] for m in a.WRITERS}
    out = precision.project(sizes, hist)
    assert out == precision.project({"tabfact": 400, "boolq": 100}, hist)
    json.dumps(out, allow_nan=False)
    assert out["independent_dispute_illustration"]["normal_80pct_count"] == 1099
    t = out["scenarios"]["technical"]
    assert t["writers"]["qwen"]["mean_split_pct"] == pytest.approx(80)
    assert t["writers"]["olmo"]["expected_groups_any_split"] == 500
    base = t["all20"]["0.35"]
    se = 100 * np.sqrt(0.35 * 0.8**2 * (1 / 100 + 1 / 400) / 4)
    assert base["qwen"]["analytic_se_pp"] == pytest.approx(se)
    assert base["equal_independent"]["analytic_se_pp"] == pytest.approx(se / np.sqrt(2))
    assert base["equal_common_rank_and_sign"]["analytic_se_pp"] == pytest.approx(se)
    assert base["equal_common_rank_and_sign"]["simulated_se_pp"] == pytest.approx(se, rel=0.04)
    assert t["first3"]["0.35"]["qwen"]["analytic_se_pp"] == pytest.approx(se / np.sqrt(0.8))
    assert out["scenarios"]["invented_sparse"]["writers"]["qwen"]["mean_split_pct"] == 10
    assert out["scenarios"]["invented_max_split"]["writers"]["olmo"]["mean_split_pct"] == 90


def test_blind_precision_zero_variance_and_rejected_inputs():
    from studies.review_or_resample import precision

    sizes = {"semtab": 11}
    hist = {m: [1, 0, 0, 0, 0, 0, 1] for m in a.WRITERS}
    out = precision.project(sizes, hist)
    p = out["scenarios"]["technical"]["all20"]["0.35"]["qwen"]
    assert p["normal_80pct_design_pp"] is None
    assert p["simulated_null_middle95_pp"] == [0, 0]
    for bad in ({"stints": 1}, {"boolq": -1}, {"unlisted": 1}, {"semtab": True}):
        with pytest.raises(ValueError):
            precision.project(bad, hist)
    for bad in ([1] * 6, [0] * 7, [1] * 6 + [-1], [1] * 6 + [np.nan], [True] * 7):
        with pytest.raises(ValueError):
            precision.project(sizes, {**hist, "olmo": bad})
