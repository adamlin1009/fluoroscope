"""Reconstruct the labels and leakage from the displayed digits."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def design():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import writer_digits

        yield writer_digits


@pytest.fixture(scope="module", params=(840279, 840280))
def panel(design, request):
    return design.panel(request.param)


def test_signed_margins_and_column_winners(panel):
    assert panel.shape == (900, 2, 2, 2, 3)
    assert panel.min() >= 100 and panel.max() <= 999
    for i, quartet in enumerate(panel):
        magnitude = 1 + i // 10 + i % 10
        gaps = quartet[:, :, 0] - quartet[:, :, 1]
        assert gaps.sum(-1).tolist() == [[-magnitude, magnitude]] * 2
        signs = np.sign(gaps[0, 0])
        assert abs(sum(signs)) == 1 and (signs != 0).all()
        assert (np.sign(gaps) == signs).all()
        dissent = np.flatnonzero(signs != sum(signs)).item()
        assert (np.abs(gaps).argmax(-1) == dissent).all()
        for left, right in zip(quartet[:, 0], quartet[::-1, 1], strict=True):
            # In each leading layout all six cells move away from a tied center.
            center = (left + right) // 2
            assert (center[0] - center[1]).sum() == 0
            assert (center % 100 >= 17).all() and (center % 100 <= 82).all()
            half, remainder = divmod(magnitude, 6)
            steps = [half] * (6 - remainder) + [half + 1] * remainder
            delta = (right - left) * [[1], [-1]]
            assert sorted(delta.ravel()) == [2 * step for step in steps]


def test_all_lookups_on_each_balanced_feature(panel):
    # Exact exchangeability works even for a nonmonotone ranking function.
    features = [Counter() for _ in range(3)]
    for false, true in panel.reshape(-1, 2, 2, 3):
        keys = []
        for table in (false, true):
            rows = ["".join(map(str, row)) for row in table]
            leading = tuple(s[::3] for s in rows)
            digits = [sum(map(int, s)) for s in rows]
            tenths = [sum(map(int, s[2::3])) for s in rows]
            lower = [sum(int(s[i : i + 2]) for i in (1, 4, 7)) for s in rows]
            joint = ((digits[0] - digits[1]) % 9, (tenths[0] - tenths[1]) % 10)
            keys.append((leading, joint, (lower[0] - lower[1]) % 100))
        for counts, a, b in zip(features, *keys, strict=True):
            counts[a, b] += 1
    for counts in features:
        assert counts == {(b, a): n for (a, b), n in counts.items()}
    assert len(features[1]) == 90


def test_wider_residue_collision_is_impossible(design, panel):
    calibration = design.panel(840279)
    by_residues = {}
    for pair in calibration.reshape(-1, 2, 2, 3):
        for truth, (a, b) in enumerate(pair):
            gap = int(sum(a) - sum(b))
            key = (gap % 9, gap % 100)
            assert by_residues.setdefault(key, truth) == truth
    assert len(by_residues) == 198
    rules = dict(design.rules(panel, calibration))
    for name in ("lookup_mod9_mod100", "lower_two_mod200", "full"):
        assert design.metrics(rules[name]) == (1, 1)
    # A sum of the last two digits recovers the full signed gap after reduction.
    np.testing.assert_array_equal(rules["lower_two_mod200"], rules["full"])


def test_report_preserves_residual_failures(design):
    header, *rows = design.report()
    records = [dict(zip(header, values, strict=True)) for values in rows]
    for seed in design.SEEDS:
        subset = {r["rule"]: r for r in records if r["seed"] == seed}
        assert all(r["tables"] == 3600 and r["pairs"] == 1800 for r in subset.values())
        assert {name for name, r in subset.items() if r["warning"]} == {
            "integer_truncated",
            "integer_rounded_even",
            "lookup_mod9_mod100",
            "lower_two_mod200",
        }
        for name in ("vote", "largest_gap", "tens", "old_mod9", "lookup_mod9_mod10"):
            assert subset[name]["accuracy"] == subset[name]["rank"] == "0.50000000"
        for name in ("columns_12", "columns_13", "columns_23"):
            assert subset[name]["accuracy"] == "0.50000000"
            assert 0.5 <= float(subset[name]["rank"]) < 0.501
        assert any(
            subset[name]["rank"] != "0.50000000"
            for name in ("columns_12", "columns_13", "columns_23")
        )


def test_balance_rejects_changed_margins_and_crossing(design):
    tables = design.panel(840280)
    broken = tables.copy()
    broken[0, 0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="signed gaps"):
        design.verify_balance(broken)
    broken = tables.copy()
    broken[0, 0, 0, :, 0] += 100
    with pytest.raises(ValueError, match="leading layouts"):
        design.verify_balance(broken)
