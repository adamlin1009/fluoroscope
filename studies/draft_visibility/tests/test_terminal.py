import numpy as np

from studies.draft_visibility.terminal import COLS, compare, pairs
from studies.draft_visibility.text_match import classify, inspect_case


def test_strict_prefix_and_no_repaired_substitution():
    thesis = "The reason is in both delivered drafts.\nVERDICT "
    a, b = thesis + "YES", thesis + "NO"
    assert classify(a, b) == "exact"
    assert classify(a, b + ".") == "near"
    assert classify(a, b.replace("drafts.", "drafts!")) == "near"
    assert (
        classify(a, b.replace("The reason is in both delivered drafts.", "Different.")) == "other"
    )
    calls = {}
    for i, t in enumerate((a, b, None, a, b, None)):
        vote = None if t is None else int(t == a)
        calls[f"w{i}"] = dict(
            vote=vote,
            delivery=None,
            delivered=t,
            attempts=[dict(text=t, answer=vote)],
            layout=None if i < 2 else "line",
        )
    assert pairs(calls) == {thesis: [[(1, True), (4, False)], [(0, True), (3, False)]]}


def test_exact_yields_and_missing():
    for label in range(2):
        for vals, expected in [([0, 1], 1), ([1, 0], -1), ([None, 1], 0)]:
            v, _ = compare(label, 0, vals, True, True, False, ["reason", "reason"])
            assert v[COLS.index("signed")] == expected
            assert v[COLS.index("same_reason_flip")] == abs(expected)
    w = np.array([0, 0, 1, 1, 2, 2])
    r = np.tile(w, (3, 1))
    text = ["A.\nVERDICT NO"] * 2 + ["A.\nVERDICT YES"] * 2 + [None, None]
    a, n, b = inspect_case(w, r, text)
    np.testing.assert_allclose(a[0], [0.2, 0.2, 0.2])
    assert n == 6 and not b
    assert not np.any(a[1:])
