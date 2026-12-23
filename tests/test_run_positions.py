from itertools import permutations
from pathlib import Path

import pytest


def test_dissenter_permutations_and_claim_direction(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_run_positions import evidence

    for order in permutations(range(3)):
        rows = [
            " | ".join([label, *(str(vals[i]) for i in order)])
            for label, vals in (("A", (74, 73, 69)), ("B", (70, 70, 70)))
        ]
        for first, second in permutations(rows):
            p = "cue\nunits\nheader\n" + first + "\n" + second
            positive, index = evidence(p, "A", "YES")
            assert index == order.index(2) + 1
            assert positive[f"run{index}"] == -1
            assert positive[f"winner_dev{index}"] == -3
            assert positive["median"] == 3
            assert evidence(p, "B", "NO") == (positive, index)
            with pytest.raises(ValueError):
                evidence(p, "A", "NO")


def test_tied_column_is_not_strict_agreement(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_run_positions import evidence

    p = "cue\nunits\nheader\nB | 70 | 70 | 70\nA | 70 | 74 | 69"
    values, index = evidence(p, "B", "NO")
    assert index == 0
    assert values["run1"] == values["median"] == 0
