from pathlib import Path

import pytest


def test_joint_boundaries(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from ensemble_decision import decisions

    rows = []
    for b in range(6):
        for truth, change in (("NO", -80 + (b == 1)), ("YES", 16 + (b == 2))):
            identifiers = {
                "subset": "full",
                "group": "all",
                "block": str(b),
                "truth": truth,
            }
            for k, count in (("original", 200), ("averaged", 200 + change)):
                rows.append(dict(identifiers, metric=k, errors=count, decisions=1600))
            rows.append(
                dict(
                    identifiers, metric="averaged_minus_original", effect_pp=change / 16
                )
            )
    assert [r["meets_both"] for r in decisions(rows)] == [
        True,
        False,
        False,
        True,
        True,
        True,
    ]
    rows[0]["errors"] = 190
    with pytest.raises(ValueError, match="Contrast"):
        list(decisions(rows))
