"""Fabricated paired banks only. No filesystem, model calls or source data."""

import json
from itertools import combinations

import pytest

from studies.review_or_resample import gold_sensitivity as gold
from studies.review_or_resample.reference import six_draw


def _bank(sizes):
    rows = []
    for c, n in zip(gold.PUBLISHED, sizes, strict=True):
        for j in range(n):
            for writer in gold.WRITERS:
                rows.append(
                    dict(
                        corpus=c,
                        group=f"private-{c}-{j}",
                        id=f"example-{c}-{j}",
                        writer=writer,
                        drafts=[0, 0, 1, 1, 0, 0],
                        reads=[[1] * 6 for _ in range(3)],
                        label=int(j % 2 == 0),
                        blind=[1, 1, 0],
                        solo=0,
                        pred={"value": float(j == 0), "risk": float(j > 0)},
                    )
                )
    return rows


def test_paired_expansion_reference_and_every_source_flip_subset():
    # Different corpus sizes, partial writer bank, failed reads and a 3-3 tie.
    rows = _bank([2, 3, 2, 2, 2])
    rows[0]["reads"][0][1] = None
    rows[1]["drafts"][1] = 1
    rows[3]["drafts"][5] = None
    for reader in rows[3]["reads"]:
        reader[5] = None
    out = gold.analyze(rows)
    assert out == gold.analyze(rows[::-1] + [{"corpus": "stints"}])
    public = json.dumps(out, allow_nan=False)
    assert "private-" not in public and "example-" not in public
    result = out["review_minus_sample6"]

    # Independently price both labels using the supplied vectorized scorer.
    # Recount every subset on the tiny roster, keeping writer pairs intact.
    prices = []
    for c in gold.PUBLISHED:
        subset = [r for r in rows if r["corpus"] == c]
        by_label = []
        for flip in (0, 1):
            altered = [dict(r, label=r["label"] ^ flip) for r in subset]
            policy, _ = six_draw.block(altered)
            effect = (policy["review"] - policy["sample6"])[:, 0]
            by_label.append(effect.reshape(-1, 2).mean(axis=1) * 20 / (len(subset) // 2))
        prices.extend(zip(*by_label, strict=True))
    all_points = []
    for k in range(len(prices) + 1):
        for subset in combinations(range(len(prices)), k):
            score = sum(p[int(i in subset)] for i, p in enumerate(prices))
            all_points.append((k, score))
    point = all_points[0][1]
    assert result["correct_pp"] == pytest.approx(point)
    assert result["wrong_pp"] == pytest.approx(all_points[-1][1])
    assert result["fewest_flips_to_null"] == min(
        k for k, score in all_points if point * score <= 1e-10
    )
    for k, bounds in result["up_to_k_flips_correct_pp"].items():
        values = [x for m, x in all_points if m <= int(k)]
        assert bounds == pytest.approx([min(values), max(values)])


def test_shared_reference_cancels_opposite_writer_effects():
    rows = _bank([2] * 5)
    for r in rows[1::2]:
        r["reads"] = [[0] * 6 for _ in range(3)]
        r["drafts"] = [1 - x for x in r["drafts"]]
    result = gold.analyze(rows)["review_minus_sample6"]
    assert result["label_sensitive_sources"] == result["fewest_flips_to_null"] == 0
    assert result["up_to_k_flips_correct_pp"]["1"] == [0.0, 0.0]


def test_coverage_can_preclude_nullification_even_if_all_labels_change():
    rows = _bank([2] * 5)
    for r in rows:
        r["reads"][0] = [None] * 6
        r["drafts"] = [1, 0, 0, 1, 0, 1]
    result = gold.analyze(rows)["review_minus_sample6"]
    assert result["correct_pp"] == result["wrong_pp"] == -45.0
    assert result["defer_pp"] == 90.0
    assert result["fewest_flips_to_null"] is None
    assert result["up_to_k_flips_correct_pp"]["10"] == [-45.0, -45.0]


def test_transfer_fractional_boundary_invalid_starts_and_direction():
    rows = _bank([12, 12, 12, 0, 0])
    for j, row in enumerate(rows[::2]):
        i = j % 12
        row["label"] = int(i != 2)
        row["pred"] = {"value": float(i < 2), "risk": float(i == 2)}
        row["drafts"] = [0, 0, 0, 1, 1, 1]
        if i not in (0, 1, 2):
            row["reads"] = [[0] * 6 for _ in range(3)]
        if i == 11:
            row["drafts"][0] = None
            for reader in row["reads"]:
                reader[0] = None
            row["pred"] = None
        rows[2 * j + 1]["label"] = row["label"]
    out = gold.analyze(rows)
    assert out["review_minus_sample6"]["missing_corpora"] == ["boolq", "tabfact"]
    v = out["value_minus_risk"]
    # Select 1.1 of 11 per task. Value splits 1.1 between two rescues.
    # Risk takes one spoil and 0.01 of each other eligible case.
    assert v["sources"] == 36 and v["label_sensitive_sources"] == 9
    assert v["correct_pp"] == pytest.approx(100 * (1.1 + 1 - 0.02) / 12)
    assert v["up_to_k_flips_correct_pp"]["1"][0] == pytest.approx(v["correct_pp"] - 200 / 36)
    assert v["fewest_flips_to_null"] == 4
    # Changing every binary reference reverses the sign on complete panels.
    reverse = gold.analyze([dict(r, label=1 - r["label"]) for r in rows])["value_minus_risk"]
    assert reverse["correct_pp"] == -v["correct_pp"]
    assert reverse["fewest_flips_to_null"] == 4


def test_transfer_lost_correct_has_no_symmetric_spoil():
    rows = _bank([2, 2, 2, 0, 0])
    for j, row in enumerate(rows):
        row["label"] = 0
        row["reads"] = [[0] * 6 for _ in range(3)]
        if j % 4 == 0:
            row["reads"][0][0] = None
    v = gold.analyze(rows)["value_minus_risk"]
    assert v["correct_pp"] == pytest.approx(-10 / 3)
    assert v["wrong_pp"] == 0
    assert v["fewest_flips_to_null"] == 3
    assert v["up_to_k_flips_correct_pp"]["1"][1] == pytest.approx(-20 / 9)


def test_transfer_unequal_corpora_and_later_draws_cannot_change_the_result():
    rows = _bank([2, 4, 8, 2, 2])
    for row in rows:
        if row["corpus"] != "ruletaker":
            row["reads"] = [[0] * 6 for _ in range(3)]
    before = gold.analyze(rows)
    # One task gains 0.2 from a reversal of an error plus 0.2 from avoiding
    # a spoil. Divide by its two sources, then by three equally weighted tasks.
    v = before["value_minus_risk"]
    assert v["correct_pp"] == pytest.approx(20 / 3)
    assert v["fewest_flips_to_null"] == 1
    assert v["up_to_k_flips_correct_pp"]["1"][0] == 0.0
    for row in rows:
        for a in (row["drafts"], *row["reads"]):
            a[3:] = [None] * 3
        if row["writer"] == "qwen":
            row["pred"] = {"value": -1, "risk": 0}
            row["reads"] = [[None] * 6 for _ in range(3)]
    after = gold.analyze(rows)
    assert after["value_minus_risk"] == v
    assert after["review_minus_sample6"] != before["review_minus_sample6"]


@pytest.mark.parametrize("field", ["writer", "label", "group", "id", "pred", "drafts"])
def test_reject_unpaired_and_malformed_inputs(field):
    rows = _bank([2] * 5)
    rows[0][field] = {
        "writer": "qwen",
        "label": 0,
        "group": "different",
        "id": "different",
        "pred": {"value": 0, "risk": float("nan")},
        "drafts": [None] * 6,
    }[field]
    with pytest.raises(ValueError):
        gold.analyze(rows)
