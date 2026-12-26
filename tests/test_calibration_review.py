"""Check review computations separately from the archived study."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/research/reviews/calibration"


@pytest.fixture(scope="module")
def lib():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        import calibration_review
        import calibration_review_gap

        yield calibration_review, calibration_review_gap


def test_separation_and_threshold_with_ties(lib):
    cr, _ = lib
    for values in product((0, 1, 2), repeat=6):
        x = np.array(values).reshape(-1, 2)
        errors = []
        gaps = []
        for orient in (-1, 1):
            z = x * orient
            gaps.append(z[:, 1].min() - z[:, 0].max())
            for cutoff in range(-3, 4):
                errors.append(((z > cutoff) != np.array([False, True])).sum())
        assert min(errors) == cr.fewest_errors(x)
        strict, quasi, constant = cr.separation(x.min(axis=0), x.max(axis=0))
        assert strict == (min(errors) == 0)
        assert quasi == (max(gaps) == 0 and len(set(values)) > 1)
        assert constant == (len(set(values)) == 1)


def test_scaled_slopes_against_sklearn(lib):
    from sklearn.linear_model import LogisticRegression

    cr, _ = lib
    rng = np.random.default_rng(103)
    x = rng.normal(size=(1, 10, 2, 5, 2)) * 4 + np.arange(5)[:, None]
    x[0, :, :, 0] = 4
    x[0, :, :, 1, 1] += 1
    for lb, std in product([0.1, 1, 10], [True, False]):
        slopes, offsets = cr.scaled_fit(x, lb, std)
        for j in range(5):
            raw = x[0, :, :, j].reshape(-1, 1)
            xs = (raw - raw.mean()) / (raw.std() or 1) if std else raw
            clf = LogisticRegression(alpha=lb, tol=1e-11, max_iter=1000).fit(
                xs, np.tile([0, 1], 20)
            )
            np.testing.assert_allclose(
                clf.decision_function(xs),
                slopes[0, j] * raw[:, 0] + offsets[0, j],
                rtol=1e-6,
                atol=1e-6,
            )


def test_gap_pairing_and_duplicate_folds(lib):
    _, g = lib
    rng = np.random.default_rng(124)
    x = rng.normal(size=(2, 240, 2, 2, 5, 2))
    x[..., 1] += 0.45
    x[:, :, :, 1] = x[:, :, :, 0]
    sample = np.repeat(np.arange(240), rng.integers(1, 4, size=240))
    predicted = np.zeros((2, 2, 240, 2, 2, 5, 2))
    for test, z in g.conversions(x, sample):
        predicted[:, :, test] = z
    np.testing.assert_array_equal(*predicted)
    np.testing.assert_allclose(
        g.gap_advantage(x, sample),
        g.study.advantage(predicted[:, :, sample]).mean(axis=(2, 3, 4, 5)),
    )
    # Changing every score in a held-out fold cannot change that fold's
    # learned conversions. Check an untouched example in that same fold.
    old = g.oof(x)
    x[:, 5:120:5] += 1
    for k, v in g.oof(x).items():
        np.testing.assert_array_equal(old[k][:, 0], v[:, 0])


def test_gap_raw_recount_using_metadata(lib):
    """Separate optimizer, explicit labels, request IDs and fold keys, no margin tensor."""
    from calibration_fold_check import folds
    from sklearn.linear_model import LogisticRegression

    cr, _ = lib
    prompts, records, _ = cr.replay.verify_files(cr.replay.PUBLIC)
    fold = folds(prompts)
    scores = {p["request_id"]: j for j, p in enumerate(prompts)}
    assert len(scores) == 9600
    fits = cr.study.FITS
    margins = np.full((len(fits), len(scores)), np.nan)
    for i, fit in enumerate(fits):
        for r in records[fit]:
            margins[i, scores[r["request_id"]]] = r["logp_yes"] - r["logp_no"]
    assert np.isfinite(margins).all()
    truth = np.array([p["truth"] == "YES" for p in prompts])
    frame = np.array([p["frame"] == "mention" for p in prompts])
    held = np.array([fold[p["family"]] for p in prompts])
    cue = np.array([p["cue"] for p in prompts])
    gap = np.array([p["gap"] for p in prompts])
    by_case = {
        (p["family"], p["majority"], p["gap"], p["truth"]): i
        for i, p in enumerate(prompts)
        if p["cue"] == "neutral"
    }
    named = np.array([j for j, p in enumerate(prompts) if p["cue"] != "neutral"])
    neutral = np.array(
        [by_case[p["family"], p["majority"], p["gap"], p["truth"]] for p in prompts]
    )[named]
    favor = np.array(
        [
            prompts[j]["prompt"].split("method ", 1)[1][0] == prompts[j]["named"]
            for j in named
        ]
    )
    weight = np.where(favor == truth[named], 3, 1)
    prior = np.where(favor, 1, -1) * np.log(3)
    with (OUTPUT / "gap/gap.csv").open() as f:
        expected = {
            (r["condition"], r["group"]): float(r["A_pp"]) for r in csv.DictReader(f)
        }
    for g in [1, 9]:
        z = np.full_like(margins, np.nan)
        for k, kind, opening in product(range(5), [False, True], sorted(set(cue))):
            ok = (frame == kind) & (cue == opening)
            train = ok & (held != k) & (gap == g)
            test = ok & (held == k)
            assert train.sum() == 384 and test.sum() == 192
            for i, row in enumerate(margins):
                clf = LogisticRegression(tol=1e-10, max_iter=1000).fit(
                    row[train, None], truth[train]
                )
                z[i, test] = clf.decision_function(row[test, None])
        assert np.isfinite(z).all()

        def acc(indices, z=z):
            return (
                (((z[:, indices] + prior > 0) == truth[named]) * weight).sum(axis=1)
                * 100
                / weight.sum()
            )

        expected_diff = acc(neutral) - acc(named)
        for key, sel in cr.GROUPS.items():
            assert expected_diff[sel].mean() == pytest.approx(
                expected["gap" + str(g), key], abs=1e-10
            )


def test_draw_quantiles_and_aggregate_cells(lib):
    cr, _ = lib

    def rows(name):
        with (OUTPUT / name).open() as f:
            return list(csv.DictReader(f))

    draws = rows("gap/draws.csv")
    cells = rows("gap/cells.csv")
    assert len(draws) == 1000 and len(cells) == 96
    for r in rows("gap/gap.csv"):
        group = r["group"]
        cond = r["condition"]
        values = [float(x[group + "_" + cond]) for x in draws]
        np.testing.assert_allclose(
            np.quantile(values, [0.025, 0.975]), [float(r["low"]), float(r["high"])]
        )

        def A(key, group=group):
            return np.mean(
                [
                    float(t["A_pp"])
                    for t in cells
                    if t["source"] == key and t["group"] == group
                ]
            )

        point = A(cond) if cond != "gap9_minus_gap1" else A("gap9") - A("gap1")
        assert point == pytest.approx(float(r["A_pp"]))
    panel = rows("fits/penalty.csv")
    ref = next(
        r
        for r in panel
        if r["group"] == "adapters" and r["lambda"] == "1" and r["scale"] == "raw"
    )
    with (cr.study.DOC / "results/contrasts.csv").open() as f:
        value = next(csv.DictReader(f))
    assert float(ref["C_pp"]) == pytest.approx(float(value["mean_pp"]))
