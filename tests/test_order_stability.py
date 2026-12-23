from pathlib import Path

import pytest


def test_order_changes_keep_prompt_and_model_fixed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from order_stability import ORDERS, stability

    rows = []
    for truth in ("NO", "YES"):
        other = "YES" if truth == "NO" else "NO"
        for i, d in enumerate((0, 1, 5, 6)):
            rows.extend(
                {
                    "case": "case-" + truth,
                    "fit": "base",
                    "template": str(i // 2),
                    "direction": str(i % 2),
                    "truth": truth,
                    "order": order,
                    "verdict": other if j < d else truth,
                }
                for j, order in enumerate(ORDERS)
            )
    records = list(stability(reversed(rows)))
    assert len(records) == 2
    for r in records:
        assert [r[f"errors_{i}"] for i in range(7)] == [1, 1, 0, 0, 0, 1, 1]
    for bad in (rows[1:], rows[6:], rows + rows[:1]):
        with pytest.raises(ValueError):
            list(stability(bad))
