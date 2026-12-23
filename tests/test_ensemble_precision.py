from pathlib import Path

import numpy as np


def test_signed_bounds_include_zero_and_both_sides(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import ensemble_precision as p

    labels = {c: ("NO" if i < 100 else "YES",) for i, c in enumerate(p.study.CASES)}
    scores = np.full((25, 200, 4, 6), -1.0)
    scores[2, 0, 0] = 0  # positive sign, currently NO
    scores[1, 0, 0] = 1e-8  # negative sign, currently YES
    scores[3, 0, 0] = -1e-8  # positive sign, currently NO
    scores[4, 0, 2] = 1e-3  # fixed positive contribution
    monkeypatch.setattr(p.study, "_panel", lambda rows: (labels, scores))
    first, *rest = p.bounds([])
    assert first == {
        "truth": "NO",
        "block": 0,
        "exact_zero": 1,
        "nonzero_near": 2,
        "near_yes": 1,
        "observed_pp": 0,
        "minimum_pp": 0,
        "maximum_pp": 3,
    }
    assert all(x["minimum_pp"] == x["maximum_pp"] == 0 for x in rest)
