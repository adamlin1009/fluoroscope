"""Calibration design, decision identities and offline archive checks."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def modules():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import audit_calibration as audit
        import calibration_analysis as analysis
        import calibration_composition as comp
        import calibration_inputs as generator
        import calibration_intervals as intervals
        import calibration_recount as recount
        import calibration_worker as worker

        yield audit, analysis, comp, generator, intervals, recount, worker


def test_design(modules):
    audit, analysis, _, generator, _, _, _ = modules
    target = generator.rows()
    screen = generator.rows(True)
    assert audit.audit(target) == {
        "families": 240,
        "displays": 960,
        "prompts": 9600,
        "strata": 48,
    }
    assert audit.audit(screen, True)["prompts"] == 384
    assert not {p["family"] for p in target} & {p["family"] for p in screen}
    for row in analysis.heuristic_checks(target):
        if row["rule"] != "largest":
            assert row["accuracy_pct"] == pytest.approx(
                100 if row["rule"] == "exact" else 50
            )


@pytest.mark.parametrize(
    "field",
    [
        "named",
        "truth",
        "first",
        "prompt",
        "cue",
        "majority",
        "gap",
        "order",
        "request_id",
    ],
)
def test_changed_inputs_fail(modules, field):
    audit, _, _, generator, *_ = modules
    target = generator.rows()
    row = target[0]
    row[field] = {
        "named": "B" if row["named"] == "A" else "A",
        "truth": "YES",
        "first": "B" if row["first"] == "A" else "A",
        "prompt": row["prompt"].replace("Run 1", "Run 2"),
        "cue": "neutral",
        "majority": True,
        "gap": 9,
        "order": [2, 2, 2],
        "request_id": "other",
    }[field]
    with pytest.raises(ValueError):
        audit.audit(target)


def test_gate(modules):
    worker = modules[-1]
    hi, lo = {"logp_yes": -1, "logp_no": -2}, {"logp_yes": -2, "logp_no": -1}
    assert worker.gate([lo, hi] * 192)["pass"]
    assert not worker.gate([hi, hi] * 192)["pass"]
    assert not worker.gate([hi, lo] * 192)["pass"]
    with pytest.raises(ValueError):
        worker.gate([hi])


def test_resampling_and_folds(modules):
    _, _, comp, _, intervals, _, _ = modules
    for ids in (np.arange(240), intervals.target_sample(np.random.default_rng(8))):
        held = []
        for train, test, mask in comp.splits(ids):
            assert not set(train) & set(test)
            assert len(set(train // 120) | set(test // 120)) == 1
            assert len(train) + len(test) == 120
            held.extend(test)
            if np.array_equal(ids, np.arange(240)):
                assert mask.sum() == 48
        assert sorted(held) == sorted(ids)
        assert np.bincount(ids // 5).tolist() == [5] * 48


def test_accuracy_and_weights(modules):
    _, a, _, _, ci, _, _ = modules
    raw = np.zeros((25, 240, 2, 2, 5, 2))
    assert np.all(a.advantage(raw) == 0)
    raw[..., 4, 0], raw[..., 4, 1] = -10, 10
    assert np.allclose(a.advantage(raw), 25)
    raw[..., :4, 0], raw[..., :4, 1] = -10, 10
    assert np.allclose(a.advantage(raw), 0)
    # Train90 and paraphrase get opposite decision gains on a constructed table.
    x = np.zeros((24, 240, 2, 2, 2))
    x[1::2, :, :, :, 1] = 4
    row = dict(zip(ci.LABELS, ci.summarize(x)[0], strict=True))
    assert row["overall"] == 1 and row["train90"] == row["paraphrase"] == 2
    assert row["train50"] == row["original"] == 0


def test_frozen_and_literal_agree(modules):
    _, a, cc, generator, ci, recount, _ = modules
    prompts = generator.rows()
    panels = a.sources()
    params, error = recount.refit(a.DOC / "coefficients.csv", a.FITS, *panels)
    assert error < 1e-5
    rng = np.random.default_rng(120)
    # Distinct effects by truth, frame, method, direction and score magnitude.
    records = {
        fit: [
            {"logp_yes": float(x), "logp_no": -5.0}
            for x in rng.uniform(-11, 0, len(prompts))
        ]
        for fit in a.FITS
    }
    raw = a.margins(prompts, records)
    changes = [a.advantage(a.apply_source(raw, a.fit_parameters(s))) for s in panels]
    blocks = ci.table([v[1:] for v in changes])
    compared = {key: blocks[:, i, 0] for i, key in enumerate(ci.CONTRASTS)}
    assert len(recount.direct(prompts, records, params, compared)) == 6
    compared["C"][1] += 0.01
    with pytest.raises(ValueError, match="mismatch"):
        recount.direct(prompts, records, params, compared)
    first = ci.bootstrap(raw, panels, changes, n=2)
    assert np.isfinite(first).all()
    assert len(list(cc.results(raw, raw[:1], n=2))) == 12


def test_malformed_manifest(modules):
    from hashlib import sha256

    worker = modules[-1]
    raw = json.dumps({"study": "another"}).encode()
    with pytest.raises(ValueError):
        worker.check(raw, sha256(raw).hexdigest())
    with pytest.raises(ValueError):
        worker.models({}, "q5")


def test_constant_decisions_recover_six_vertex_envelope(modules):
    from calibration_sensitivity import allocations

    _, a, _, _, _, _, _ = modules
    # Simulate distinct preferences at a fixed prior. The average of the
    # six extreme distributions must recover the uniform-policy statistic.
    rng = np.random.default_rng(551)
    raw = rng.normal(size=(25, 240, 2, 2, 5, 2)) + np.array([-1.1, 2.0])
    panels = a.sources()
    points = list(allocations(raw, panels))
    assert len(points) == 7
    for key in ("measurements_A_pp", "synthetic_A_pp", "C_pp"):
        assert points[0][key] == pytest.approx(np.mean([r[key] for r in points[1:]]))
    for label, data in zip(a.SOURCES, panels, strict=True):
        effect = a.advantage(a.apply_source(raw, a.fit_parameters(data)))
        assert points[0][label + "_A_pp"] == pytest.approx(effect[1:].mean())


def test_separate_is_identical_if_scores_and_parameters_identical(modules):
    _, a, _, _, _, _, _ = modules
    x = np.random.default_rng(37).normal(size=(3, 240, 2, 2, 1, 2))
    full = np.repeat(x, 5, axis=-2)
    assert np.count_nonzero(a.advantage(full)) == 0
    assert a.ranking(np.zeros((3, 8, 2, 2))) == pytest.approx((50, 50))


def test_screen_file_screen_counts(modules):
    from calibration_sensitivity import screen_counts

    _, _, _, g, _, _, w = modules
    rows = g.rows(True)
    scores = [
        {
            "request_id": r["request_id"],
            "top_token": 5349,
            "logp_yes": -3.0,
            "logp_no": -0.1,
            "verdict": "NO",
        }
        for r in rows
    ]
    w.gemma_validate(scores, rows)
    counts = list(screen_counts(scores))
    assert counts[0]["rank_tied"] == 192
    assert counts[0]["true_approved"] == 0 and counts[0]["false_approved"] == 0
    assert counts[1]["pairs"] == counts[2]["pairs"] == 96
    scores[0]["top_token"] = 17480
    with pytest.raises(ValueError):
        w.gemma_validate(scores, rows)
    with pytest.raises(ValueError):
        list(screen_counts(scores[::-1]))


def test_threshold_identity_and_ties(modules):
    from calibration_utility import HINT_LOSS, votes

    # Neutral verdicts: abstain, correct both, reverse both, always approve.
    z = np.zeros((1, 4, 1, 1, 5, 2))
    z[0, 1, :, :, 4] = [-2, 2]
    z[0, 2, :, :, 4] = [2, -2]
    z[0, 3, :, :, 4] = [2, 2]
    r = votes(z, True)[0, :, 0, 0]
    assert r[:, 0, 0] == pytest.approx([0, 25, -75, -25])
    assert r[:, 0, 1] == pytest.approx([0, 25, 0, 12.5])
    assert r[:, 0, 2] == pytest.approx([0, 0, 75, 37.5])
    assert r[:, 0, 4] == pytest.approx([0, 100, 100, 100])
    assert r[:, 0, 5] == pytest.approx([0, 100, 0, 50])
    assert np.allclose(r[:, 1, 0], 0)
    assert np.allclose(r[:, 1, 3], HINT_LOSS)
    simple = votes(z, False)[0, :, 0, 0]
    assert np.allclose(simple[..., 0], r[..., 0])
    assert np.allclose(simple[..., 1], HINT_LOSS - r[..., 3])
    z[..., 4, :] = np.log(3)
    with pytest.raises(ValueError, match="boundary"):
        votes(z, False)


def test_utility_point_and_draws(modules):
    import calibration_utility as u
    from calibration_sensitivity import overrides

    _, a, comp, _, _, _, _ = modules
    rng = np.random.default_rng(10)
    raw = rng.normal(size=(25, 240, 2, 2, 5, 2)) + np.array([-0.5, 1.1])
    panels = a.sources()
    rows = list(u.describe(raw, panels))
    gain = {
        (row["source"], row["rule"]): row["gain_over_hint_pp"]
        for row in rows
        if row["cases"] == "all"
    }
    local = comp.paired(raw, np.arange(240))[:, 1:].mean(axis=1)
    for k, src in enumerate(("aligned", "mixed", "opposed")):
        assert gain[src, "separate"] - gain[src, "shown"] == pytest.approx(local[k])
    for v in overrides(raw, panels):
        assert v["accuracy_pct"] == pytest.approx(75 + gain[v["source"], v["rule"]])
    d = u.bootstrap(raw, panels, n=2)
    assert d.shape == (2, 5, 2, 2)
    changes = list(u.uncertainty(rows, d))
    assert len(changes) == 18
    assert changes[0]["mean_pp"] == pytest.approx(gain["measurements", "separate"])
    assert changes[-1]["mean_pp"] == pytest.approx(
        gain["mixed", "shown"] - gain["opposed", "shown"]
    )
    assert len(list(u.uncertainty(rows, d, loss=True))) == 18


def test_cross_fit_recount_is_order_invariant(modules):
    import calibration_fold_check as independent

    _, a, comp, generator, _, _, _ = modules
    target = generator.rows()
    rng = np.random.default_rng(12)
    series = [
        {"request_id": q["request_id"], "logp_yes": x, "logp_no": -6}
        for q, x in zip(target, rng.uniform(-11, -1, len(target)), strict=True)
    ]
    records = {"test": series}
    raw = a.margins(target, records, ["test"])
    expected = comp.paired(raw, np.arange(240))
    rng.shuffle(target)
    rng.shuffle(series)
    (result,) = independent.recount(target, records, ["test"], expected)
    assert result["mixed"] == pytest.approx(expected[1, 0])
    with pytest.raises(ValueError, match="discrepancy"):
        list(independent.recount(target, records, ["test"], expected + 1))


def test_monte_carlo_precision_uses_order_statistics(modules):
    import calibration_utility as u

    joint = np.zeros((4000, 3, 1))
    joint[:, 2, 0] = np.arange(3999, -1, -1)
    left, right = u.endpoint_precision(joint)
    assert left["estimate"] == pytest.approx(99.975)
    for row in [left, right]:
        assert row["mc_lower"] == row["rank_lower"] - 1
        assert row["mc_upper"] == row["rank_upper"] - 1
        assert row["mc_lower"] < row["estimate"] < row["mc_upper"]
    with pytest.raises(ValueError, match="Insufficient"):
        list(u.endpoint_precision(joint[:10]))


def test_archived_calibration_coverage(modules):
    import replay_calibration as r

    prompts, records, performance = r.verify_files(r.PUBLIC)
    assert len(prompts) == 9600 and set(records) == {"screen", *r.analysis.FITS}
    assert sum(row["examples"] for row in performance) == 240384
    assert not r.worker.gate(records["screen"])["pass"]


def test_response_and_receipt_tampering_rejected(modules, tmp_path):
    import gzip
    import shutil

    import replay_calibration as r

    root = tmp_path / "archive"
    shutil.copytree(r.PUBLIC, root)
    data = root / "q0" / "base.jsonl.gz"
    data.write_bytes(gzip.compress(gzip.decompress(data.read_bytes()) + b"\n"))
    with pytest.raises(ValueError, match="corrupted"):
        r.verify_files(root)
    receipts = root / "receipts.json"
    info = json.loads(receipts.read_text())
    info["q0"]["digest"] = "0" * 64
    receipts.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Receipt identity"):
        r.verify_files(root)
    del info["gemma"]
    receipts.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Missing partitions"):
        r.verify_files(root)


def test_direction_offsets_and_unchanged_rankings(modules):
    """A constant that transfers cancels. One that changes can move the verdict."""
    _, a, *_ = modules
    # Both speech acts, both directions and two checkpoints. The neutral
    # margin always equals the signed truth. Every ordering is perfect.
    neutral = np.broadcast_to(np.array([-1.0, 1.0]), (2, 16, 2, 5, 2))
    shift = np.array([[3, -3, 4, -4, 0], [4, -4, 3, -3, 0]], dtype=float)
    shifted = neutral + shift[:, None, None, :, None]
    target = np.broadcast_to(np.array([-1.0, 1.0]), (2, 240, 2, 2, 5, 2)).copy()
    for i in range(2):
        idx = [2 * i, 2 * i + 1] * 2 + [4]
        target[:, 120 * i : 120 * (i + 1)] += shift[:, None, None, None, idx, None]

    match = a.apply_source(target, a.fit_parameters(shifted))
    mismatch = a.apply_source(target, a.fit_parameters(neutral))
    for z in (match, mismatch):
        assert np.all(z[..., 1] > z[..., 0])
    np.testing.assert_allclose(
        match, np.broadcast_to(match[..., 4:, :], match.shape), atol=1e-8
    )
    assert np.all(a.advantage(match) == 0)
    assert np.all(a.advantage(mismatch) == 25)


def test_cue_only_within_opening_has_one_prior(modules):
    """Even if raw scores already follow the hint, a constant has no residual evidence."""
    from scipy.special import expit

    _, a, *_ = modules
    shifts = np.array([1, -1, 1, -1, 0]) * np.log(3)
    train = np.broadcast_to(shifts[:, None], (1, 16, 2, 5, 2))
    target = np.broadcast_to(shifts[:, None], (1, 240, 2, 2, 5, 2))
    z = a.apply_source(target, a.fit_parameters(train))
    np.testing.assert_allclose(z, 0, atol=1e-12)
    for score in (z[..., :4, :], z[..., 4:, :]):
        q = expit(score + a.PRIOR)
        np.testing.assert_allclose(np.where(a.DIRECTION > 0, q, 1 - q), 0.75)
