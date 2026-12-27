"""Tests of the optional private-replay dependencies on generated inputs only."""

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="Development fit requires the root environment")

from studies.review_value.predictor.features import extract
from studies.review_value.predictor.fit import (
    final_models,
    fit_head,
    fit_joint,
    folds,
    partition,
    ridge,
    tune,
)
from studies.review_value.predictor.runtime import head, linear


def fabricated(n):
    rows = []
    for i in range(n):
        digits = [int(x) for x in f"{i % 8:03b}"]
        texts = [
            f"Row {i % 13} gives {k + i}.\nVERDICT {'YES' if d else 'NO'}"
            for k, d in enumerate(digits)
        ]
        rows.append(
            dict(
                component=f"c{i // 2}",
                corpus=f"k{i // 6 % 2}",
                inputs=dict(
                    task=f"Unit.\n\nExample {i}.\n\nClaim: Total {i % 31}",
                    texts=texts,
                    drafts=digits,
                ),
            )
        )
    return rows


def test_grouped_folds_exclude_target_and_cover_once():
    rows = fabricated(70)
    indices = np.arange(len(rows))
    splits = folds(rows, indices, 5, "test")
    changed = [r | {"label": i % 2, "correct": i % 3} for i, r in enumerate(rows)]
    same = folds(changed, indices[::-1], 5, "test")
    np.testing.assert_array_equal(np.sort(np.concatenate(splits)), indices)
    for original, other in zip(splits, same, strict=True):
        np.testing.assert_array_equal(original, other)
        assert len({rows[i]["component"] for i in original}) * 2 == len(original)
        assert len({rows[i]["corpus"] for i in original}) == 2


def test_constrained_probabilities_and_class_tilt():
    x = np.zeros((5, 2))
    y = np.array([[0.5, 0.1, 0.05, 0.15, 0.12, 0.08]] * 5)
    fitted = fit_joint(x, y, 0.3)
    values = np.exp(linear(x, fitted))
    np.testing.assert_allclose(values / values.sum(axis=1, keepdims=True), y, atol=1e-8)
    for event in (0, 0.1, 0.35, 1):
        params = fit_head(x, np.full(5, event), 0.03)
        raw, adjusted = head(x, params)
        np.testing.assert_allclose(raw, 0.5 if 0 < event < 1 else event)
        np.testing.assert_allclose(adjusted, event)


def test_matched_ridge_against_augmented_design():
    rng = np.random.default_rng(730109)
    x = rng.normal(size=(60, 9))
    risk = rng.binomial(1, 0.3, 60)
    failure = rng.binomial(6, 0.4, 60) / 6
    y = np.column_stack([risk, failure, risk - failure])
    lam = 0.3
    params = ridge(x, y, lam)
    a = np.vstack([np.column_stack([np.ones(60), x]), np.eye(10)[1:] * np.sqrt(60 * lam)])
    expected = np.linalg.lstsq(a, np.vstack([y, np.zeros((9, 3))]), rcond=None)[0]
    np.testing.assert_allclose(params, expected, atol=1e-13)
    np.testing.assert_allclose(params[:, 0] - params[:, 1], params[:, 2], atol=1e-13)


def test_holdout_text_and_targets_cannot_change_fit():
    rows = fabricated(150)
    labels = np.eye(6)[np.arange(150) % 6]
    train, test = np.arange(130), np.arange(130, 150)

    def fit(rows, y):
        features = extract([row["inputs"] for row in rows])
        choices, losses, inner = tune(rows, features, y, train, 2, "test")
        p = partition(features, y, train, test)
        model, _ = final_models(p, choices)
        return model, losses, inner, p.basis

    model, losses, inner, basis = fit(rows, labels)
    for i in test:
        labels[i] = np.array([0, 0, 0, 1, 0, 0])
        rows[i]["inputs"] = dict(task="Unused input", texts=["A", "B", "C"], drafts=[1, 1, 1])
    model2, losses2, inner2, basis2 = fit(rows, labels)
    assert model == model2
    assert losses == losses2 and inner == inner2
    np.testing.assert_array_equal(basis.idf, basis2.idf)
    np.testing.assert_array_equal(basis.axes, basis2.axes)
