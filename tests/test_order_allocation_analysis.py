"""Independent finite-policy checks, with no model outcomes."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def analysis():
    with pytest.MonkeyPatch.context() as m:
        m.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import order_allocation_analysis

        yield order_allocation_analysis


def jobs(module, pattern, n=120):
    labels = np.tile([[1, 0]], (n, 1))
    ids = [f"{i % 8 + 1:02d}{i:03d}" for i in range(n)]
    answers = np.broadcast_to(labels[:, :, None, None], (n, 2, 3, 2)).copy()
    if pattern in ("positive", "negative"):
        # Members 0 and 1 alternate informative roles with member 2
        # always a switcher. All three switchers systematically pick A.
        for i in range(n):
            answers[i, :, [i % 2, 2], :] = np.array([0, 1])
        if pattern == "negative":
            # Flip only the stable answers and leave switcher preferences intact.
            for i in range(n):
                answers[i, :, 1 - i % 2, :] = 1 - answers[i, :, 1 - i % 2, :]
    if pattern == "constant":
        answers.fill(1)
    if pattern == "one":
        answers[:, :, 1:, :] = np.array([0, 1])
    if pattern == "switch":
        answers[:] = np.array([0, 1])
    margins = np.where(answers == np.arange(2), 3.0, -3.0)
    return module.Task(ids, labels, margins)


@pytest.mark.parametrize(("label", "gain"), [("positive", 0.25), ("negative", -0.25)])
def test_feasibility_rejects_neither_sign(analysis, label, gain):
    sample = jobs(analysis, label)
    fit = analysis.gate({"net": sample, "copy": jobs(analysis, "easy")})
    assert fit["pass"] and fit["gates"]["paired_opportunity"]
    assert fit["informative_questions"] == 2 * len(sample.ids)
    assert fit["assignment"] == [0.0, 1.0, 0.0, 0.0]
    assert fit["opposed_accuracy"] == float(gain > 0)
    assert fit["aligned_accuracy"] is None
    summary, bound = analysis.summarize(sample, fit)
    direct = {r["comparator"]: r for r in summary}
    assert direct["independent"]["assigned_minus_pp"] == pytest.approx(100 * gain)
    assert direct["independent"]["state_low_pp"] == pytest.approx(100 * gain)
    assert direct["independent"]["paired_cap_pp"] == 25.0
    assert direct["independent"]["calls"] == 3
    assert direct["selected"]["calls"] == 1
    assert direct["selected_twice"]["calls"] == 2
    assert bound["against_best_pp"] <= bound["exact_pp"] + 1e-7


@pytest.mark.parametrize(
    ("fixture", "failure"),
    [("one", "distributed"), ("constant", "audit"), ("switch", "support")],
)
def test_incompetence_and_dominance(analysis, fixture, failure):
    d = jobs(analysis, fixture)
    f = analysis.gate({"net": d, "copy": d})
    assert not f["pass"] and not f["gates"][failure]
    comparisons, _ = analysis.summarize(d, f)
    assert all(r["accuracy_pct"] >= 0 for r in comparisons)
    if fixture == "constant":
        assert f["selection"] is None and f["stable_accuracy"] is None
        assert f["stable_choice"] == [1 / 3] * 3


def test_exact_protocol_on_artificial_pilot(analysis):
    rng = np.random.default_rng(301)
    n = 64
    d = analysis.Task(
        [f"{i % 7:02d}{i:03d}" for i in range(n)],
        rng.choice([0, 1], size=(n, 1)) ^ np.array([0, 1]),
        rng.normal(size=(n, 2, 3, 2)),
    )
    f = analysis.gate({"net": d, "copy": jobs(analysis, "easy")})
    policies = analysis.probabilities(d, f)
    arms = list(product((0, 1), repeat=3))
    counts = [0] * 4
    a = []
    for i, m in enumerate(d.margins.reshape(-1, 3, 2)):
        decision = {
            o: int(sum(int(m[j, k] < 0) ^ k for j, k in enumerate(o)) >= 2)
            for o in arms
        }
        a.append(sum(decision.values()) / 8)
        # Expected correct over independent draws via the table identity.
        stable = [j for j in range(3) if (m[j, 0] < 0) != (m[j, 1] < 0)]
        if len(stable) == 1:
            for order in range(4):
                pick = int(m[stable[0], 0] < 0)
                counts[order] += int(
                    decision[arms[order]] == decision[arms[7 - order]] == pick
                )
        assert policies["independent"][i] == a[-1]
    assert f["opposition_by_scheme"] == counts
    rows, env = analysis.summarize(d, f)
    diff = {r["comparator"]: r["assigned_minus_pp"] for r in rows}
    assert sum(
        r["contribution_pp"] for r in analysis.breakdown(d, f)[:3]
    ) == pytest.approx(diff["independent"])
    for result in analysis.switch_cost(d, f):
        assert result["net_pp"] == pytest.approx(diff[result["baseline"]])
    assert env["nearest_pp"] + 1e-8 >= env["relaxed_pp"] >= env["exact_pp"] - 1e-8


def test_selector_cannot_use_ineligible_counties(analysis):
    d = jobs(analysis, "easy", n=40)
    v = jobs(analysis, "one", n=40)
    d.margins[15:] = v.margins[15:]
    eligible, w, _ = analysis.select(d)
    assert eligible == 25
    assert w.tolist() == [1.0, 0.0, 0.0]
    d.margins[15] = d.margins[14]
    assert analysis.select(d) == (24, None, None)
