"""Independent numerical controls for the exploratory decision-loss calculation."""

from itertools import combinations, permutations, product

import numpy as np
import pytest

from .loss import ENDS, mass, summarize, names


def loss(y, vote, price):
    if vote is None:
        return price
    return float(y != vote)


def brute(d, price):
    totals = [0.0] * 4
    for start in combinations(range(6), 3):
        initial = {d["drafts"][s] for s in start}
        if initial != {0, 1}:
            continue
        for order in permutations(range(3)):
            v = [d["reads"][j][slot] for j, slot in zip(order, start, strict=True)]
            verdict = sorted(v)[1] if None not in v else None
            for i, choice in enumerate([*d["blind"], d["solo"]]):
                totals[i] += loss(d["label"], verdict, price) - loss(d["label"], choice, price)
    return totals


def test_independent_assignment():
    rng = np.random.default_rng(787)
    values = [0, 0, 1, 1, None]
    for y, s in product((0, 1), product((0, 1, None), repeat=6)):
        row = dict(
            drafts=list(s),
            reads=rng.choice(values, (3, 6)).tolist(),
            blind=rng.choice(values, 3).tolist(),
            label=y,
            solo=rng.choice(values),
        )
        raw = np.array(mass(row, "all20"))
        np.testing.assert_array_equal(raw[:, 0], brute(row, 0))
        np.testing.assert_array_equal(raw[:, 1], brute(row, 1))
        np.testing.assert_allclose(
            0.65 * raw[:, 0] + 0.35 * raw[:, 1], brute(row, 0.35), atol=1e-10
        )
        recovered = dict(
            row, recovered=row["reads"], blind_recovered=row["blind"], solo_recovered=row["solo"]
        )
        assert mass(recovered, "recovered") == mass(row, "all20")


def test_quartiles_and_affine_envelope():
    z = np.random.default_rng(7).normal(size=(401, 48))
    report = summarize(z)
    assert len(set(names())) == 48
    diffs = z[1:] - z[0]
    center = diffs.reshape(400, 24, len(ENDS))
    assert report["common_width_pp"] == pytest.approx(np.quantile(np.abs(diffs).max(axis=1), 0.95))
    for x in [0, 0.1, 0.25, 0.5, 0.9, 1]:
        y = np.abs(center @ [1 - x, x]).max(axis=1)
        assert np.all(y <= np.abs(diffs).max(axis=1) + 1e-14)
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(z[:, :47])
