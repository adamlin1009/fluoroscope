"""Exhaustive checks on the anonymous representation released with the pilot."""

from collections import Counter
from itertools import product

import pytest

from design import completion
from public_review import pattern_counts
from recount import anonymous_pattern


def test_all_ternary_review_grids():
    hist = Counter()
    truth = {}
    for cells in product((None, 0, 1), repeat=9):
        grid = [cells[i : i + 3] for i in (0, 3, 6)]
        lo, hi = completion(grid)
        worst = max(abs(lo), abs(hi))
        varies = None if None in cells else sum(len(set(r)) > 1 for r in grid)
        stats = worst, hi - lo, varies
        code = anonymous_pattern(grid)
        assert stats == truth.setdefault(code, stats)
        hist[code] += 1
    assert sum(hist.values()) == 3**9
    for code, n in hist.items():
        worst, width, varies = truth[code]
        out = pattern_counts({code: n})
        assert out["possible"] == n * (worst != 0)
        assert out["sixths"] == n * worst
        assert out["squared_sixths"] == n * worst**2
        assert out["width"] == n * width
        if varies is None:
            assert sum(out["varying"]) == sum(out["magnitudes"]) == 0
        else:
            assert out["varying"][varies] == out["magnitudes"][worst] == n


@pytest.mark.parametrize("tag,n", [("1" * 9, 1), ("0" * 9, 0), ("x" * 8, 1), ("0" * 8 + "y", 2)])
def test_reject_invalid_anonymous_counts(tag, n):
    with pytest.raises(AssertionError):
        pattern_counts({tag: n})
