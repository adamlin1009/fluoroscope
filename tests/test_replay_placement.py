"""Validate the condensed placement scores with an independent integer recount."""

from pathlib import Path

import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import replay_placement

    return replay_placement


def test_archived_placement(replay, tmp_path):
    out = tmp_path / "placement"
    estimate = replay.replay(replay.DOC / "observations", out)
    assert estimate["regime"] == "narrow_minus_wide"
    assert estimate["metric"] == "overall"
    assert replay.io.inventory(out) == replay.io.inventory(replay.DOC / "results")


def test_reject_different_sign(replay):
    panel, scores = replay.verify(replay.DOC / "observations")
    wrong = {f"block_{b}_pp": 999 for b in range(6)}
    with pytest.raises(ValueError, match="failed independent count"):
        replay.direct(panel, scores, wrong)


def test_best_case_envelope(replay):
    import reviewer_value

    # Report the leftmost maximizer when the gain is flat.
    for a, m, n, q, gain in (
        (0, 0, 25, 0.5, 25),
        (5, 45, 25, 0.75, 10),
        (0, 100, 20, 0.8, 0),
        (25, 25, 20, 0.5, -5),
        (30, 10, 15, 0.5, -5),
        (40, 80, 70, 0.5, -10),
    ):
        assert reviewer_value.best_case(a, m, n) == pytest.approx((q, gain))


def test_value_matches_planned_and_retrospective(replay):
    import csv

    import reviewer_value
    from risk_curve import PAIRS, panel

    rows = list(reviewer_value.results())
    with (replay.DOC / "results/effects.csv").open() as f:
        uniform = next(
            r
            for r in csv.DictReader(f)
            if (r["regime"], r["majority"], r["metric"])
            == ("uniform", "all", "overall")
        )
    for row, fit in zip(rows[3:], ("base", "balanced", "skewed"), strict=True):
        assert row["uniform75_pct"] == pytest.approx(float(uniform[fit]))
    with PAIRS.open() as f:
        check = panel(csv.DictReader(f)).mean(axis=(0, 1))
    for row, rates in zip(rows[1:3], check, strict=True):
        assert row["misleading_pct"] == pytest.approx(rates[0, 2])
        assert row["accurate_pct"] == pytest.approx(rates[1, 2])


def test_calibration_does_not_peek(replay):
    import numpy as np
    import placement_calibration as cal

    raw = np.random.default_rng(1).normal(size=(1, 144, 2, 5, 2))
    split = cal.folds()
    first = cal.cross_fit(raw, split)
    held = np.flatnonzero(split == 0)
    raw[:, held[0]] += 4
    second = cal.cross_fit(raw, split)
    np.testing.assert_allclose(first[:, held[1:]], second[:, held[1:]], atol=0, rtol=0)
    with pytest.raises(ValueError, match="Unbalanced"):
        cal.cross_fit(raw, split * 0)


def test_equal_scores_and_perfect_evidence(replay):
    import numpy as np
    import placement_calibration as cal

    raw = np.zeros((1, 3, 1, 5, 2))
    estimates, ranks = cal.metrics(raw, raw)
    np.testing.assert_allclose(ranks, 50)
    for rule in ("neutral_plus_name", "named_adjusted"):
        np.testing.assert_allclose(estimates[rule][0, :3], 25)
    raw[..., 0], raw[..., 1] = -3, 3
    estimates, ranks = cal.metrics(raw, raw)
    np.testing.assert_allclose(ranks, 100)
    for data in estimates.values():
        np.testing.assert_allclose(data[0, :3], 0)


def test_rank_does_not_compare_siblings(replay):
    import numpy as np
    import placement_calibration as cal

    raw = np.zeros((1, 2, 2, 5, 2))
    raw[:, 0] += 10
    raw[..., 1] += 1
    # Every within-family comparison ranks correctly. Only the high family
    # beats the other family's false scores, independent of gap.
    np.testing.assert_allclose(cal.metrics(raw, raw)[1], 100)
    np.testing.assert_allclose(cal.different_families(raw), 50)


def test_logistic_solution(replay):
    import numpy as np
    import placement_calibration as cal
    from sklearn.linear_model import LogisticRegression

    raw = np.random.default_rng(5).normal(size=(1, 12, 2, 5, 2))
    raw[..., 1] += 1
    slope, intercept = cal.fit_parameters(raw)
    for k in range(5):
        model = LogisticRegression(tol=1e-11).fit(
            raw[0, :, :, k].reshape(-1, 1), np.tile([0, 1], 24)
        )
        assert slope[0, k] == pytest.approx(model.coef_[0, 0], abs=1e-6)
        assert intercept[0, k] == pytest.approx(model.intercept_[0], abs=1e-6)


def test_transfer_resampling(replay):
    import csv

    import numpy as np
    import transfer_uncertainty as audit

    p, m = audit.inputs()
    check = audit.paired(p, m, np.arange(6))
    with (replay.DOC / "transfer.csv").open() as f:
        saved = [
            float(r["mean"])
            for r in csv.DictReader(f)
            if r["metric"] == "external_minus_adjusted_pp" and r["arm"] != "base"
        ]
    np.testing.assert_allclose(check.ravel(), saved)
    with (replay.DOC / "transfer.csv").open() as f:
        original = {
            (r["target"], r["arm"], r["metric"]): float(r["mean"])
            for r in csv.DictReader(f)
            if r["rule"] == "paired"
        }
    for r in audit.summarize(p, m, 2):
        assert r["mean"] == pytest.approx(original[r["target"], r["arm"], r["metric"]])
    rng = np.random.default_rng(2)
    for _ in range(10):
        block, measurement, placement = audit.resample(rng)
        assert len(block) == 6
        count = np.bincount(measurement, minlength=105)
        assert count[35] == count[46] == count[93]
        assert len(measurement) == 103 + 2 * count[35]
        np.testing.assert_array_equal(np.bincount(placement // 24), [24] * 6)
    # Repeated blocks have proportional weight, including the single-block limit.
    repeated = audit.paired(p, m, np.array([0] * 6))
    expected = audit.contrast(m[:4], p[:4]).reshape(2, 2).mean(axis=0)
    np.testing.assert_allclose(repeated[1], expected)
    np.testing.assert_allclose(audit.draws(p, m, 2), audit.draws(p, m, 2))
