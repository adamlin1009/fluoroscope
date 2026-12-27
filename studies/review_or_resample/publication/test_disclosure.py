from copy import deepcopy

import pytest

from .disclosure import coarsen, restrict, vet


def test_nonempty_cells_and_tail_are_conserved():
    observed = [[0, 1, 0.02, 1], [1, 20, 0.12, 0.2], [4, 15, 0.4, 0], [8, 2, 0.8, 1]]
    out = coarsen(observed)
    assert [r[:3] for r in out] == [[0, 1, 21], [4, 8, 17]]
    for j in (2, 3):
        assert sum(n * vals[j - 2] for _, _, n, *vals in out) == pytest.approx(
            sum(row[1] * row[j] for row in observed)
        )
    assert coarsen(observed[:1]) == []
    with pytest.raises(ValueError):
        coarsen(observed[::-1])


def test_originals_remain_private_and_unchanged():
    row = {
        "valid": 100,
        "calibration": {
            "risk": {"bins": [[0, 1, 0.01, 1], [1, 99, 0.11, 0]], "deciles": [[0.3, 0.4]] * 10},
            "harm": {"ece": 0.12345678, "bins": [[0, 1, 0.01, 1], [1, 99, 0.11, 0]]},
        },
    }
    reports = {
        "swaps": {"histogram": {"test": 4}},
        "routing": {"by_task": {"task": {"qwen": row, "olmo": deepcopy(row)}}},
    }
    before = deepcopy(reports)
    limited, count = restrict(reports)
    vet(limited)
    assert before == reports
    assert count["published_bins"] == 22
    values = limited["routing"]["by_task"]["task"]["olmo"]["calibration"]
    assert len(values["risk"]["deciles"]) == 10
    assert values["risk"]["interval_bins"] == []
    assert values["harm"]["ece"] == 0.123
    assert values["harm"]["interval_bins"][0][:3] == [0, 1, 100]
    for bad in (
        before,
        {"histogram": []},
        {"responses": 9},
        {"raw": True},
        {"foo": [1] * 1000},
        {"interval_bins": [[0, 0, 1, 0, 1]]},
    ):
        with pytest.raises(ValueError):
            vet(bad)
