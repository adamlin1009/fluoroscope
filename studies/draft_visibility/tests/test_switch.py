"""A swap can reveal dependence without establishing causal effects of a bare verdict."""

from types import SimpleNamespace

import numpy as np

from studies.draft_visibility.reviews.switch_recount import check_symmetry
from studies.draft_visibility.switch import collapse, focal


def test_issued_switch_identity_and_extreme_behaviors():
    check_symmetry()
    w = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 2, 2]])
    copy = np.broadcast_to(w[:, None, :], (2, 3, 6))
    for j in range(3):
        x = focal(w, copy, j)
        np.testing.assert_allclose(x["signed"], 1)
        np.testing.assert_allclose(x["reader_signed"], 1)
        np.testing.assert_allclose(x["pivotal"], 1)
        assert x["same_reverse"][0] == 0
        y = focal(w, np.zeros_like(copy), j)
        assert np.all(y["signed"] == 0)
        other = copy.copy()
        other[:, j] = np.where(w == 2, 2, 1 - w)
        np.testing.assert_allclose(focal(w, other, j)["signed"], -1)


def test_new_answer_counts_keep_direction_after_relabeling():
    rng = np.random.default_rng(372)
    w = np.repeat(
        np.array([[1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 2, 2], [0, 0, 1, 0, 0, 2]]), 40, axis=0
    )
    r = rng.integers(3, size=(len(w), 3, 6))
    b = rng.integers(3, size=(len(w), 3))

    def run(mapping):
        return collapse(SimpleNamespace(drafts=mapping[w], reads=mapping[r], blind=mapping[b]))

    main = run(np.array([0, 1, -1]))
    changed = run(np.array([1, 0, -1]))
    for metric in ("signed", "reader_signed", "different", "reverse", "one_sided", "pivotal"):
        np.testing.assert_allclose(main["split", metric], changed["split", metric], atol=1e-14)
    np.testing.assert_allclose(main["split", "weight"], np.repeat([0.9, 0.2, 0], 40))
    np.testing.assert_allclose(
        main["three_each", "same_reverse"], changed["three_each", "same_reverse"]
    )
