"""Fabricated decisions only. Independent checks of counts and source inference."""

from functools import cache
from itertools import permutations, product
from random import Random

import numpy as np
import pytest

from studies.review_or_resample import analysis, recount
from studies.review_or_resample.reference import six_draw


def _copy(w, y=1):
    return {
        "drafts": list(w),
        "label": y,
        "reads": [list(w) for _ in range(3)],
        "blind": [1, 1, 0],
        "solo": 0,
    }


def _rows(corpora=(*recount.PUBLIC, "stints"), size=8):
    rng = Random(631)
    rows = []
    for index, corpus in enumerate(corpora):
        for g in range(size + index):
            for variant in range(3 if corpus == "stints" else 1):
                group = f"{corpus}-{g}"
                common = {
                    "corpus": corpus,
                    "group": group,
                    "id": f"{group}-{variant}",
                    "blind": [1, None if g % 3 == 0 else g % 2, 0],
                    "blind_recovered": [1, g % 2, 0],
                    "solo": None if g % 5 == 0 else 0,
                    "solo_recovered": 0,
                }
                for m in recount.WRITERS:
                    w = rng.choices([0, 1], k=6)
                    if g % 7 == 1:
                        w[rng.randrange(6)] = None
                    row = {**_copy(w, g % 2), **common, "writer": m}
                    r = [[None if x is None else rng.randrange(2) for x in w] for _ in range(4)]
                    if g % 3 == 0:
                        r[0][0] = None
                    if g % 8 == 0:
                        r[3][1] = None
                    filled = [
                        [v if v is not None or w[j] is None else 0 for j, v in enumerate(xs)]
                        for xs in r
                    ]
                    row.update(
                        reads=r[:3],
                        recovered=filled[:3],
                        fourth=r[3] if g % 4 == 0 else None,
                        fourth_recovered=filled[3] if g % 4 == 0 else None,
                    )
                    rows.append(row)
    rng.shuffle(rows)
    return rows


def test_all_writer_patterns_and_both_labels():
    rng = Random(140)
    banks = []
    for w in product((1, 0, None), repeat=6):
        base = _copy(w)
        for j, r in enumerate(base["reads"]):
            base["reads"][j] = [None if x is None else rng.choice((0, 1, None)) for x in r]
        base["blind"] = rng.choices((0, 1, None), k=3)
        base["solo"] = rng.choice((0, 1, None))
        banks.extend([base, dict(base, label=0)])
    expected, facts = six_draw.block(banks)
    actual = [recount.enumerate_row(r) for r in banks]
    for name, values in expected.items():
        np.testing.assert_allclose(values, [r.mass[name] for r in actual], rtol=0, atol=1e-14)
    for name, values in facts.items():
        np.testing.assert_allclose(values, [r.rates[name] for r in actual], rtol=0, atol=1e-14)


def test_all_partial_three_by_three_grids():
    # Independent vote locations include all 27 with-replacement assignments.
    all_routes = [(a, 3 + b, 6 + c) for a, b, c in product(range(3), repeat=3)]
    spread = [(a, 3 + b, 6 + c) for a, b, c in permutations(range(3))]
    shared = [(j, j + 3, j + 6) for j in range(3)]

    def counts(grid, routes):
        c = d = 0
        for i, j, k in routes:
            votes = grid[i], grid[j], grid[k]
            if None in votes:
                d += 1
            else:
                c += sum(votes) >= 2
        n = len(routes)
        return c / n, (n - c - d) / n, d / n

    @cache
    def extrema(grid):
        if None in grid:
            j = grid.index(None)
            low, high = [extrema(grid[:j] + (v,) + grid[j + 1 :]) for v in (0, 1)]
            return min(low[0], high[0]), max(low[1], high[1])
        effect = counts(grid, spread)[0] - counts(grid, shared)[0]
        return effect, effect

    bank = _copy([1, 0, 1, 1, 1, 0])
    biggest = 0.0
    for grid in product((0, 1, None), repeat=9):
        bank["reads"] = [list(grid[j : j + 3]) + [1] * 3 for j in (0, 3, 6)]
        actual = recount.enumerate_row(bank, first=True)
        assert actual.mass["review"] == counts(grid, spread)
        assert actual.mass["always_shared"] == counts(grid, shared)
        assert actual.mass["iid"] == counts(grid, all_routes)
        coded = tuple(-1 if x is None else x for x in grid)
        bounds = analysis._assignment_extrema((True,) * 3, coded)
        expected = extrema(grid) * 2
        biggest = max(biggest, *(abs(a - b) for a, b in zip(bounds, expected, strict=True)))
    assert biggest < 1e-14


def test_complement_and_slot_reordering():
    for n in range(7):
        row = _copy([1] * n + [0] * (6 - n))
        result = recount.enumerate_row(row)
        assert result.rates["switch"] == (0, 1, 0.4, 0, 0.4, 1, 0)[n]
        assert result.rates["writer_term"] == (0, 0, -0.2, 0, 0.2, 0, 0)[n]
        assert result.rates["own_minus_other"] == 0
        assert result.mass["writer3"] == result.mass["review"]
        assert result.mass["stop5"] == result.mass["sample5"] == result.mass["sample6"]
        sampling_gain = result.mass["sample6"][0] - result.mass["writer3"][0]
        assert sampling_gain == pytest.approx(result.rates["writer_term"])
        rotated = recount.enumerate_row(_copy(row["drafts"][1:] + row["drafts"][:1]))
        assert rotated.rates == result.rates
        for p in result.mass:
            if not p.startswith("slot"):
                assert result.mass[p] == rotated.mass[p]


def test_first_three_tie_and_stop_on_failure():
    tie = recount.enumerate_row(_copy([1, 1, 0, 0, 0, 1]), first=True)
    assert tie.mass["sample6"] == (0.5, 0.5, 0)
    assert tie.mass["sample5"] == tie.mass["stop5"] == (2 / 3, 1 / 3, 0)
    assert tie.rates["stop5_calls"] == 14 / 3
    failing = recount.enumerate_row(_copy([1, 1, 0, 1, None, None]), first=True)
    assert failing.mass["sample5"] == failing.mass["sample6"] == (0, 0, 1)
    assert failing.mass["stop5"] == (1 / 3, 0, 2 / 3)
    assert failing.rates["stop5_calls"] == 4
    invalid = recount.enumerate_row(_copy([1, 1, None, 1, 0, 1]), first=True)
    assert invalid.mass["always_shared"] == (2 / 3, 0, 1 / 3)
    assert invalid.mass["shared_valid"] == invalid.mass["review"] == (0, 0, 1)
    assert invalid.mass["iid"] == (8 / 27, 0, 19 / 27)
    assert invalid.mass["iid_valid"] == (0, 0, 1)


def test_a_permanently_wrong_panel_can_win_the_trigger_comparison():
    row = _copy([1, 1, 1, 1, 0, 0])
    row["reads"] = [[0] * 6 for _ in range(3)]
    result = recount.enumerate_row(row)
    assert result.rates["own_minus_other"] == 0.2
    assert result.rates["review_term"] == 0
    assert result.mass["review"][0] == 0.2
    assert result.mass["writer3"][0] == 0.8
    assert result.mass["sample6"][0] == 1


def test_recovery_and_replacement():
    r = _copy([1, 1, 0, 0, 0, 1])
    r["reads"] = [[1] * 6, [1] * 6, [0] * 6]
    r["recovered"] = [x[:] for x in r["reads"]]
    r["reads"][0][0] = None
    r.update(blind_recovered=r["blind"], solo_recovered=0, fourth=[0] * 6, fourth_recovered=[0] * 6)
    natural = recount.enumerate_row(r, first=True)
    fixed = recount.enumerate_row(r, first=True, recovered=True)
    larger = recount.enumerate_row(r, first=True, replace="llama")
    assert natural.mass["review"] == (2 / 3, 0, 1 / 3)
    assert fixed.mass["review"] == (1, 0, 0)
    assert larger.mass["review"] == larger.mass["fresh_panel"] == (0, 1, 0)
    r["recovered"][1][0] = 0
    with pytest.raises(ValueError, match="changed an observed"):
        recount.enumerate_row(r)


def test_refit_random_in_each_draw():
    # The random probability is 1/2 in the original, but 0 or 1 on the two
    # resamples that repeat a source. Both selected draws include an invalid.
    cases = [_copy([1, 1, 0, 1, 1, 1]), _copy([0] * 6), _copy([None] * 6)]
    cases[0]["reads"] = [[0] * 6] * 3
    cases[1]["reads"] = [[1] * 6] * 3
    records = {m: [recount.enumerate_row(r, first=True) for r in cases] for m in recount.WRITERS}

    class Fixed:
        @staticmethod
        def multinomial(n, probabilities, size):
            assert n == 3 and probabilities == [1 / 3] * 3 and size == 3
            return np.array([[2, 0, 1], [0, 2, 1], [0, 0, 3]])

    mass, rates = recount._resample(records, 3, Fixed(), 3)
    np.testing.assert_equal(rates["conditional_rate"][:, 0], [0.5, 1, 0, 0])
    np.testing.assert_equal(mass["random"][:, 0, 0], [1 / 3, 0, 0, 0])
    np.testing.assert_equal(mass["random"][:, 0, 2], [1 / 3, 1 / 3, 1 / 3, 1])


def test_unequal_corpora_equal_writers_and_stints_exclusion():
    rows = _rows()
    for r in rows:
        r.update(_copy([1, 1, 1, 1, 0, 0]))
        effect = r["corpus"] == "stints" or (r["corpus"] == "boolq" and r["writer"] == "qwen")
        reads = [[int(not effect)] * 6] * 3
        r.update(reads=reads, recovered=reads, blind_recovered=r["blind"], solo_recovered=0)
    roster = [r for r in rows if r["writer"] == "qwen"]
    out = recount.audit(rows, roster=roster, reps=317)
    assert out["locked_roster_checked"]
    np.testing.assert_allclose(out["five_task_review_minus_sample6_pp"], [-8] * 3, atol=1e-13)
    assert out == recount.audit(rows[::-1], roster=roster, reps=317)


def test_irregular_groups_and_replicate_batches():
    result = recount.audit(_rows(), reps=511)
    assert result["comparisons"]["reference_row"] == result["writer_inputs"] * 48
    assert result["comparisons"]["reference_interval_pp"] == 693
    assert max(result["maximum_absolute_difference"].values()) < 1e-10
    rows = _rows(("tabfact",))
    for r in rows:
        r.update(_copy([None] * 6))
        for k in recount.EXTRA_KEYS:
            del r[k]
    out = recount.audit(rows, reps=10)
    assert out["five_task_review_minus_sample6_pp"] is None


def test_schema_and_whole_group_removal():
    rows = _rows(("tabfact",))
    roster = [r for r in rows if r["writer"] == "qwen"]
    with pytest.raises(ValueError, match="roster"):
        recount.audit([r for r in rows if r["group"] != roster[0]["group"]], roster=roster, reps=5)
    bad = [
        rows[:-1],
        rows + rows[-1:],
        [dict(rows[0], label=True), *rows[1:]],
        [dict(rows[0], solo=1), *rows[1:]],
        [dict(rows[0], group=""), *rows[1:]],
        [dict(rows[0], drafts=[None] * 6), *rows[1:]],
        [dict(rows[0], fourth=[0] * 6, fourth_recovered=None), *rows[1:]],
        [dict(rows[0], reads=[[True] * 6] * 3), *rows[1:]],
    ]
    for changed in bad:
        with pytest.raises(ValueError):
            recount.audit(changed, reps=3)


def test_aggregate_audit_detects_wrong_endpoints_and_panel():
    rows = _rows(("tabfact",))
    result = analysis.run(rows, reps=50)
    receipt = recount.audit(rows, result, reps=50)
    assert receipt["production_checked"]
    assert receipt["comparisons"]["production_interval_pp"] > 400
    olmo = result["by_task"]["tabfact"]["writers"]["olmo"]
    random = olmo["all20"]["review_minus"]["random"]["correct"]
    random[1] += 0.1
    with pytest.raises(AssertionError, match="random"):
        recount.audit(rows, result, reps=50)
    random[1] -= 0.1
    alt = olmo["panels_recovered"]["replace_gemma"]
    alt["policies"]["fresh_panel"]["defer"][0] += 0.1
    with pytest.raises(AssertionError, match="fresh_panel"):
        recount.audit(rows, result, reps=50)


def test_group_weights_and_links_through_excluded_sources():
    rows = _rows(("tabfact", "stints"))
    links = [
        ["tabfact-1", "excluded"],
        ["excluded", "tabfact-3"],
        ["tabfact-6", "tabfact-1"],
        ["stints-2", "stints-6"],
    ]
    result = analysis.run(rows, links=links, reps=179)
    assert result["by_task"]["tabfact"]["linked_components"] == 6
    assert result["by_task"]["stints"]["linked_components"] == 8
    receipt = recount.audit(rows, result, reps=179, links=links[::-1])
    assert receipt["source_links_checked"]
    with pytest.raises(AssertionError, match="components"):
        recount.audit(rows, result, reps=179, links=links[:-1])
    with pytest.raises(ValueError, match="crosses corpora"):
        recount.audit(rows, links=[*links, ["excluded", "stints-4"]], reps=5)
