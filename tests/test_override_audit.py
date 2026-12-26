"""Distribution-free checks of the public audit plus tests against the fixed archive."""

import csv
import math
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def public():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import override_audit

        yield override_audit


def record(a, p, q=0.75):
    return {
        "advice": "x",
        "rule": "y",
        "calibration": "z",
        "q": q,
        **dict(zip(a.CELLS, p.ravel(), strict=True)),
    }


@pytest.mark.parametrize(
    "t,hint,predicted", [(0, 0.25, 25), (1, 0.5, 0), (2, 0.5, -50), (3, 0.75, 25)]
)
def test_response_types(public, t, hint, predicted):
    p = np.zeros((4, 2))
    p[t] = [1 - hint, hint]
    stats = public.audit(p, 0.75)
    assert stats["estimate_pp"] == pytest.approx(predicted)
    lo, hi = public.bounds(p, 0.75, 0)
    assert lo[0] == pytest.approx(predicted)
    assert hi[0] == pytest.approx(predicted)
    assert stats["lower_pp"] <= predicted <= stats["upper_pp"]


@pytest.mark.parametrize("q", [0.51, 0.75, 0.9, 1.0])
def test_generating_law_and_extremes(public, q):
    rng = np.random.default_rng(85203)
    for _ in range(4):
        # Draw the joint mass of decision type and *truth*. Generate the actual
        # hint independently at rate q. Compare against a literal enumerator.
        table = rng.dirichlet(np.ones(8)).reshape(4, 2)
        observed = np.zeros((4, 2))
        gain = 0
        for t, row in enumerate(table):
            for truth, mass in enumerate(row):
                for hint in (0, 1):
                    w = mass * (q if hint == truth else 1 - q)
                    observed[t, hint] += w
                    result = int(public.ANSWERS[t, hint])
                    gain += w * (int(result == truth) - int(hint == truth))
        est = public.audit(observed, q)
        assert est["estimate_pp"] == pytest.approx(100 * gain)
        easy = public.bounds(observed, q, 0)
        assert [x[0] for x in easy] == pytest.approx([100 * gain] * 2)
        lo, hi = public.bounds(observed, q, 1)
        assert [lo[0], hi[0]] == pytest.approx([est["lower_pp"], est["upper_pp"]])


def test_fail_closed_and_restrict_balance(public):
    p = np.zeros((4, 2))
    p[3, 1] = 1
    rows, grid, _ = public.summarize([record(public, p)])
    assert rows[0]["compatible"] == 0
    assert not any(r["feasible"] for r in grid if r["balanced"])
    assert rows[0]["implied_accuracy_pct"] > 100
    assert rows[0]["lower_pp"] == rows[0]["upper_pp"] == 0
    # With all hints YES and 75% accuracy the NO class has 0% accuracy.
    assert public.bounds(p, 0.75, 0.25) is None
    assert public.bounds(p, 0.75, 0.75) is not None
    with pytest.raises(ValueError, match="Unexpected fields"):
        public.summarize([{**record(public, p), "gold": 1}])
    with pytest.raises(ValueError, match="Duplicate"):
        public.summarize([record(public, p)] * 2)
    with pytest.raises(ValueError, match="No observations"):
        public.summarize([])


@pytest.mark.parametrize("q", [0.5, 0, 1.1, np.nan])
def test_unstable_or_invalid_reliability(public, q):
    with pytest.raises(ValueError):
        public.audit(np.full((4, 2), 0.125), q)


def test_malformed_mass_and_infeasible_witness(public):
    p = np.full((4, 2), 0.125)
    for bad in (p * 0.5, p.T, p + np.nan, -p):
        with pytest.raises(ValueError):
            public.audit(bad, 0.75)
    with pytest.raises(ValueError, match="observable"):
        public.witness(p, 0.75, p, 0.1, False)
    bad = 0.75 * p
    bad[0, 0] -= 0.02
    bad[1, 1] += 0.02
    with pytest.raises(ValueError, match="conditional"):
        public.witness(p, 0.75, bad, 0, False)
    with pytest.raises(ValueError, match="prior"):
        public.witness(p, 0.75, bad, 1, True)


def test_same_observation_opposite_gains(public):
    # The population always gives a fixed answer. It agrees with the hint
    # 68% agreement still forces improvement within this restriction.
    p = np.zeros((4, 2))
    p[0] = [0.34, 0.16]
    p[3] = [0.16, 0.34]
    lo, hi = public.bounds(p, 0.75, 0.1, True)
    assert [lo[0], hi[0]] == pytest.approx([5 / 3, 15])
    # At the 62.5% break-even agreement under independence, both signs fit.
    p[0] = [0.3125, 0.1875]
    p[3] = [0.1875, 0.3125]
    lo, hi = public.bounds(p, 0.75, 0.1, True)
    assert [lo[0], hi[0]] == pytest.approx([-50 / 3, 50 / 7])
    for val, x in (lo, hi):
        assert public.witness(p, 0.75, x, 0.1, True) == pytest.approx(val)
    low, high = public.bounds(p, 0.75, 0, True)
    assert low[0] == pytest.approx(high[0])
    assert low[0] == pytest.approx(0)


def test_exact_binomial_power(public):
    import replay_override_audit as r

    for n in r.BUDGETS:
        k, p = r.power(n, 0.7)
        assert sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n <= 0.025
        assert sum(math.comb(n, i) for i in range(k - 1, n + 1)) / 2**n > 0.025
        assert 0 < p <= 1
        assert r.power(n, 0.3)[1] == pytest.approx(p)
    assert r.power(50, 0.5)[1] == ""
    assert r.power(25, 1)[1] == 1


def test_archive_replays_and_uses_only_observables(public, tmp_path):
    import replay_override_audit as r

    gold = r.DOC / "results"
    out = tmp_path / "validation"
    r.replay(out)
    assert {p.name for p in out.iterdir()} == {p.name for p in gold.iterdir()}
    for path in out.iterdir():
        assert path.read_bytes() == (gold / path.name).read_bytes()
    unlabeled = tmp_path / "no-labels"
    assert public.unlabeled(gold / "observed.csv", unlabeled) == (16, 4)
    for path in unlabeled.iterdir():
        assert path.read_bytes() == (gold / path.name).read_bytes()
    with (out / "bounds.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 160
    for row in rows:
        if row["delta"] == "1.0":
            assert row["feasible"] == "1"
    with pytest.raises(FileExistsError):
        public.unlabeled(gold / "observed.csv", unlabeled)
