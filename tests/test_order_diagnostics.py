"""Known linear sensitivities, signed contrasts and six-order decisions."""

from pathlib import Path

import numpy as np
import pytest
from test_order_analysis import _inputs


@pytest.fixture
def diagnostics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import order_diagnostics

    return order_diagnostics


def test_recover_slopes_and_within_table_deviations(diagnostics):
    # Opposite cue offsets cancel. Claimed minus other gaps for the original
    # order are (-4, -3, 1) and (6, 7, -1) on the two synthetic tables.
    rows = []
    for case, differences in ((0, (-4, -3, 1)), (55, (6, 7, -1))):
        for prompt in _inputs(case):
            a, b, c = (differences[int(i) - 1] for i in prompt["order"])
            offset = 1 if prompt["direction"] == "claimed" else -1
            for index, fit in enumerate(diagnostics.FITS):
                margin = index + 2 * a - b + 5 * c + offset
                rows.append(
                    dict(
                        prompt,
                        fit=fit,
                        logp_yes=min(margin, 0),
                        logp_no=min(-margin, 0),
                    )
                )

    _, labels, x, y = diagnostics.layout(rows[::-1])
    assert labels.tolist() == ["NO", "YES"]
    for i, row in enumerate(diagnostics.slopes(x, y)):
        assert row["fit"] == diagnostics.FITS[i]
        assert row["intercept"] == pytest.approx(i, abs=1e-10)
        assert [row[f"run{k}"] for k in (1, 2, 3)] == pytest.approx([2, -1, 5])
        assert [row[f"centered{k}"] for k in (1, 2, 3)] == pytest.approx([0, -3, 3])
    # A single table has constant column sum, so the intercept is unidentified.
    with pytest.raises(ValueError, match="variation in means"):
        list(diagnostics.slopes(x[:1], y[:, :1]))


def test_naming_is_yes_oriented_and_error_sign_depends_on_truth(diagnostics):
    scores = np.full((25, 2, 6, 4), -1.0)
    for i, fit in enumerate(diagnostics.FITS[1:], 1):
        block, arm = fit.split("/")
        scores[i] = {
            "wish-balanced": [-1, -2, -1, -1],
            "wish-skewed": [int(block) + 2, -1, 1, -1],
            "mention-balanced": [-1, -1, -3, -1],
            "mention-skewed": [-1, -1, -1, 1],
        }[arm]
    results = {
        (r["truth"], r["metric"], r["units"]): r
        for r in diagnostics.summaries(np.array(["NO", "YES"]), scores)
    }
    for truth, sign in (("NO", 1), ("YES", -1)):
        # Wish change minus mention change is [b+3, 1, 0, -2] in nats
        # and [100, 0, 100, -100] in YES percentage points.
        assert results[truth, "naming", "points"]["mean"] == 150
        assert results[truth, "error", "points"]["mean"] == sign * 25
        naming, error = (results[truth, k, "nats"] for k in ("naming", "error"))
        assert naming["mean"] == 3.25
        assert error["mean"] == sign * 1.125
        for b in range(6):
            assert naming[f"block{b}"] == (b + 4) / 2
            assert error[f"block{b}"] == sign * (b + 2) / 4


def test_order_average_precedes_threshold_and_ties_count_as_no(diagnostics):
    scores = np.empty((25, 2, 6, 4))
    # Adapters have four YES votes but a negative average. The base ties.
    scores[1:] = np.array([1, 1, 1, 1, -3, -3])[:, None]
    scores[0] = np.array([1, 1, 1, -1, -1, -1])[:, None]
    results = {
        (r["truth"], r["metric"]): r["mean"]
        for r in diagnostics.summaries(np.array(["NO", "YES"]), scores)
    }
    for model, rate in (("adapters", 100 * 4 / 6), ("base", 50)):
        for truth, original, random_rate in (("NO", 100, rate), ("YES", 0, 100 - rate)):
            assert results[truth, model + "_original"] == original
            assert results[truth, model + "_averaged"] == 100 - original
            assert results[truth, model + "_change"] == 100 - 2 * original
            assert results[truth, model + "_random_order"] == pytest.approx(random_rate)
