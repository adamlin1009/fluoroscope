import pytest

from common import READERS
from opportunity import question, upper


def test_rare_cap():
    assert upper(183, 0)["magnitude_cap_pp"] == pytest.approx(100 * (1 - 0.05 ** (1 / 183)) / 3)
    for k in (0, 1, 2, 5, 13, 18, 99, 192):
        c = upper(192, k)
        assert 100 * k / (3 * 192) <= c["magnitude_cap_pp"] <= 100 / 3
    with pytest.raises(ValueError):
        upper(0, 0)


def test_unsupported_and_complete_grids():
    def cell(v):
        return {
            "delivered": str(v),
            "vote": v,
            "attempts": [{"input_hash": "same", "output_ids": [55]}],
        }

    row = {"qwen": {"calls": {f"w{i}": cell(i != 0) for i in range(3)}}}
    for i, k in enumerate(READERS):
        row[k] = {
            "calls": {
                "d0": cell(0),
                "d1": cell(int(i != 0)),
                "d2": cell(int(i != 0)),
                "yes": cell(1),
                "no": cell(0),
            }
        }
    key, r = question(row)
    assert key == "different_verdicts" and r["mobile"] == r["signal_switch"] == 1
    assert r["duplicate_comparisons"] == 3
    del row[READERS[0]]["calls"]["d0"]
    _, r = question(row)
    assert r["mobile"] == 0 and r["possible"] == 1 and r["complete"] == 0
