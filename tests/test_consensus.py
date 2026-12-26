"""Independent finite checks. No calls to models or DIAL required."""

from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog

from fluoroscope.consensus import (
    TABLES,
    by_schedule,
    events,
    fit_many,
    matched_vertices,
    opportunity,
    thresholds,
)
from fluoroscope.order_assignment import ballots


@pytest.fixture(scope="module")
def cli():
    with pytest.MonkeyPatch.context() as m:
        m.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import consensus_data
        import consensus_study
        import consensus_theory

        yield consensus_data, consensus_study, consensus_theory


def test_three_judges():
    np.testing.assert_array_equal(ballots(TABLES), by_schedule(TABLES))
    for y in (0, 1):
        out = events(TABLES, np.full(64, y))
        for i, row in enumerate(TABLES):
            total = (row == y).sum()
            for j, s in enumerate(product((0, 1), repeat=2)):
                sums = [
                    sum(a[bit ^ o] == y for a, o in zip(row, (0, *s), strict=True))
                    for bit in (0, 1)
                ]
                hit = sum(k >= 2 for k in sums)
                agree = sum(k in (0, 3) for k in sums)
                bad = sums.count(0)
                assert list(out[i, j]) == [2, hit, agree, bad]
                assert hit == total - 2 - agree + 2 * bad


def test_every_possible_ballot_with_ties_and_omissions():
    x = np.array(list(product(range(-1, 3), repeat=6))).reshape(-1, 3, 2)
    scores = events(x, np.zeros(len(x)))
    for j, order in enumerate(product((0, 1), repeat=2)):
        for i, row in enumerate(x):
            a = np.zeros(4)
            for bit in (0, 1):
                v = [q[o ^ bit] for q, o in zip(row, (0, *order), strict=True)]
                if set(v) <= {0, 1}:
                    a += [1, v.count(0) >= 2, len(set(v)) == 1, sum(v) == 3]
            assert list(a) == list(scores[i, j])


def test_no_lookahead():
    x = np.array([[[1, -1], [1, 0], [1, 0]], [[1, 2], [1, 0], [1, 0]]])
    z = events(x, np.ones(2))
    assert z[:, 0, :].tolist() == [[1, 1, 1, 0], [1, 1, 1, 0]]
    assert z[:, 4, :].tolist() == [[1, 1, 1, 0], [1, 1, 1, 0]]
    with pytest.raises(ValueError):
        fit_many(z)


def test_identity_over_all_thresholds(cli):
    _, _, theory = cli
    records = theory.verify()
    for n in (3, 5, 7):
        a, b = [
            r
            for r in records
            if r["members"] == n and r["threshold"] == n and r["fixed_through"] == n - 1
        ]
        m = n // 2
        assert b["majority"] - a["majority"] == (-1) ** (m + 1) * comb(2 * m, m) / 2**n
        assert b["coverage"] == a["coverage"]
    for n in (5, 7):
        signs = []
        for r in records:
            if (
                r["members"] == n
                and r["threshold"] == n
                and r["assignment"] == "shared"
            ):
                (s,) = [
                    z
                    for z in records
                    if z["block_sizes"] == r["block_sizes"]
                    and z["threshold"] == n
                    and z["assignment"] != "shared"
                ]
                assert s["wrong_fraction"] > r["wrong_fraction"]
                signs.append(np.sign(s["majority"] - r["majority"]))
        assert set(signs) == {-1, 1}
    with pytest.raises(ValueError):
        thresholds(np.ones((5, 4)))


def test_fits_maxima_and_bounds_vs_independent_linear_program():
    rng = np.random.default_rng(984302)
    for _ in range(4):
        x = TABLES[rng.integers(64, size=5)]
        top = width = 0
        for y in product([0, 1], repeat=len(x)):
            total = events(x, np.asarray(y)).sum(0)
            cov, acc, err = total[:4, [2, 1, 3]].T
            fit = fit_many(total[None])[0]
            assert np.allclose(fit.sum(1), 1)
            assert np.allclose(fit[:2, :4] @ cov, cov.mean())
            vals = []
            for cost, w in zip((-acc, err), fit[:2, :4], strict=True):
                p = linprog(
                    cost, A_eq=np.vstack((np.ones(4), cov)), b_eq=[1, cov.mean()]
                )
                assert p.success and abs(p.fun - cost @ w) < 1e-9
                vals.append(p.x @ acc)
            top = max(top, vals[0] - acc.mean())
            width = max(width, vals[0] - vals[1])
        z = opportunity(x)
        assert z["max_range"] == pytest.approx(width / (2 * len(x)))
        assert z["max_gain"] == pytest.approx(top / (2 * len(x)))


def test_empty_and_constant_slice():
    assert np.allclose(matched_vertices([0, 0, 0, 0]), np.eye(4))
    f = fit_many(np.zeros((1, 7, 4), int))[0]
    assert np.allclose(f[:2, :4], 0.25) and np.allclose(f[2, 4:], 1 / 3)
    assert np.allclose(matched_vertices([0, 1, 2, 1]) @ np.arange(4)[[0, 1, 2, 1]], 1)
    with pytest.raises(ValueError):
        opportunity(np.full((2, 3, 2), 2))


def test_mapping_and_grouping(cli):
    data, _, _ = cli
    prompts = ["How?", " how? ", "Question A", "Question B"]
    meta = [{"id": str(i), "prompt": q} for i, q in enumerate(prompts)]
    record = {
        "panel_judge": "j",
        "judge": "j",
        "dataset_index": 0,
        "record_id": "0",
        "choice": "a",
        "condition_id": "swapped_anonymous",
        "response_order_default": False,
        "displayed_a_original_side": "model_b",
        "displayed_b_original_side": "model_a",
        "is_anonymous": True,
        "raw_response": "a 3",
        "canonical_verdict": "model_b",
    }
    board = data.assemble(meta, [record])
    assert board.votes[0, 0].tolist() == [-1, 1]
    assert board.groups[0] == board.groups[1]
    for extra in (
        {"canonical_verdict": "model_a"},
        {"raw_response": "b 2"},
        {"record_id": "1"},
        {"response_order_default": True},
    ):
        with pytest.raises(ValueError):
            data.assemble(meta, [record | extra])
    with pytest.raises(ValueError):
        data.assemble(meta, [record, record])
    assert not {"human_winner", "winner"} & set(data.FIELDS)


def test_expected_rates_and_paired_bootstrap(cli):
    data, study, _ = cli
    x = np.repeat(TABLES, 3, axis=0)
    y = np.tile([0, 1, 2], 64)
    z = study.audit_rows(x, y)
    active = data.disputed(x)
    assert not z[y == 2].any()
    idx, a, w = study.sample_audits(
        np.random.default_rng(876), z, np.flatnonzero(active), 32
    )
    assert all(len(set(row)) == 25 for row in idx)
    assert np.all(a[:, 0, 0] == 2 * (y[idx] < 2).sum(axis=1))
    assert np.allclose(w.sum(-1), 1)
    total = study.totals(x, y)
    assert np.array_equal(total[:, 0], total[:, 1])
    curves = study.contrast(w[:, None] @ study.quantities(total.sum(0))[None])
    assert curves.shape == (32, 2, 6) and np.allclose(curves, 0)
    g = np.arange(len(x)) // 3
    res = study.joint(4, g, active, z, g + 64, total, n=10, inner=5)
    assert res.shape == (10, 2, 6)
    assert np.allclose(res[:, 0], res[:, 1])
    np.testing.assert_allclose(res[..., 1] + res[..., 2], res[..., 3] / 500, atol=1e-12)
    rate = study.rates(np.array([0.8, 0.6, 0.5, 0.1]))
    assert np.allclose(rate, [0.8, 0.75, 0.5, 100, 0.2])
