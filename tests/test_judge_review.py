"""Check the planning calculations and the source-only review package."""

from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def lib():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import review_resources

        yield review_resources


def test_conditional_power_by_enumeration(lib):
    k = lib.tails(36)
    assert (k[:6] == -1).all()

    def accept(n, x):
        return 40 * sum(comb(n, i) for i in range(x + 1)) <= 2**n

    for n, t in enumerate(k):
        assert accept(n, int(t))
        assert not accept(n, int(t) + 1)
    q = Fraction(2, 5)
    delta = Fraction(1, 10)
    weights = {1: (q + delta) / 2, -1: (q - delta) / 2, 0: 1 - q}
    prob = Fraction(0)
    for outcomes in product((-1, 0, 1), repeat=7):
        m = sum(x != 0 for x in outcomes)
        if min(outcomes.count(1), outcomes.count(-1)) <= k[m]:
            weight = Fraction(1)
            for v in outcomes:
                weight *= weights[v]
            prob += weight
    y = lib.given_counts(k, float(q), float(delta))
    assert lib.power(7, float(q), y) == pytest.approx(float(prob))
    assert lib.power(
        7, float(q), lib.given_counts(k, float(q), -float(delta))
    ) == pytest.approx(float(prob))
    assert np.all(lib.given_counts(k, 0.08, 0) <= 0.05)
    with pytest.raises(ValueError):
        lib.given_counts(k, 0.03, 0.2)


def test_review_source_scope_and_precision(lib):
    import tomllib

    from check_review_outputs import normalize
    from pack_review import paths, versions

    locked = versions(tomllib.loads(Path("uv.lock").read_text())["package"])
    assert "numpy" in locked and "python-dateutil" in locked
    assert "torch" not in locked and "transformers" not in locked
    for key, file in paths().items():
        assert Path(file).is_file()
        assert not Path(key).is_absolute() and ".." not in Path(key).parts
        assert not any(
            x in key.split("/")
            for x in ("artifacts", "votes", "decisions", "results", ".git", ".env")
        )
        if key.endswith(".csv"):
            assert Path(key).stem in {"sources", "packet", "original"}
    assert normalize("001") == "001"
    assert normalize("0.02341211") == "0.023412"
    assert normalize("-1.53e-15") == "0.000000"


def test_recorded_estimates_match_score_tables(lib):
    import csv
    import hashlib

    root = Path("docs/research")
    shp = root / "local-information"
    rb = root / "monotone"
    report = (shp / "README.md").read_text()
    summary = (root / "audits.md").read_text()

    def load(file):
        with file.open(newline="") as fd:
            return list(csv.DictReader(fd))

    def signed(v):
        return f"{float(v):+.3f}".replace("-", "−")

    def interval(row, names):
        a, b, c = (signed(row[k]) for k in names)
        return f"{a} [{b}, {c}]"

    main = ("majority", "unrestricted", "single")
    details = load(shp / "results/comparisons.csv")
    for r in details:
        printed = interval(
            r, ("weighted_minus_other_pp", "conditional_low", "conditional_high")
        )
        if r["comparator"] in main:
            assert printed in summary
        if r["oracle"] == "0":
            assert f"| {float(r['other_pct']):.3f}% | {printed} |" in report
    for r in load(rb / "results/intervals.csv"):
        if r["reference"] in main:
            assert interval(r, ("estimate_pp", "lower_pp", "upper_pp")) in summary
    bounds = {r["comparator"]: r for r in load(shp / "sensitivity/joint.csv")}
    for r in load(shp / "results/finite.csv"):
        q = bounds[r["features"]]
        target = f"| {float(r['ceiling_pct']):.3f}% | {signed(r['difference_pp'])} | [{signed(q['joint_low'])}, {signed(q['joint_high'])}] |"
        assert target in report
    for folder, lo, hi, key in [
        (rb, "lower", "upper", "reference"),
        (shp, "joint_low", "joint_high", "comparator"),
    ]:
        single = next(
            r for r in load(folder / "sensitivity/joint.csv") if r[key] == "single"
        )
        assert f"[{signed(single[lo])}, {signed(single[hi])}]" in summary
    review = root / "reviews/selection"
    packet = hashlib.sha256((review / "packet.md").read_bytes()).hexdigest()
    assert packet in (review / "README.md").read_text()


def test_sizing_table_and_planning_claims(lib):
    import csv

    review = Path("docs/research/reviews/selection")
    with (review / "resources.csv").open() as fd:
        saved = list(csv.DictReader(fd))
    assessment = Path("docs/research/assessment.md").read_text()
    for r, p in zip(saved, lib.estimates(), strict=True):
        assert set(r) == set(p)
        for k, v in p.items():
            if isinstance(v, str):
                assert r[k] == v
            else:
                assert float(r[k]) == pytest.approx(v, abs=1e-9, rel=1e-10)
        assert p["power"] >= 0.8 > p["previous_grid_power"]
        if p["scenario"] == "stanford_mean" or p["difference_pp"] == 1:
            check = f"| {p['evaluation_cases']:,} | {p['expected_eval_labels']:,.0f} | {p['p95_eval_labels']:,} |"
            assert check in assessment
