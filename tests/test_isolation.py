"""Positive and negative controls for procedure comparisons."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import isolation_analysis as ia

    cases = json.loads((ia.first.DOC / "cases.json").read_text())
    return ia, cases


def test_exact_reuse(panel):
    ia, cases = panel
    rows = ia.original(cases)
    targets = {r["request_id"]: r for r in ia.requests(cases)}
    assert len(rows) == 464 and len(targets) == 1566
    for row in rows:
        reduced = targets[ia.key(row, "only")]
        assert (reduced["gold"], reduced["truth"], reduced["claim_row"]) == (
            row["gold"],
            row["truth"],
            row["claim_row"],
        )
        assert reduced["prompt"].splitlines()[-2:] == row["prompt"].splitlines()[-2:]
        assert targets[ia.key(row, "full")]["prompt"] == row["prompt"]


def test_arms_and_coverage(panel):
    ia, cases = panel
    rows = [r for r in ia.original(cases) if r["mode"] == "main"]
    new = {
        r["request_id"]: {
            "text": "|".join(r["gold"]),
            "verdict": "YES" if r["truth"] else "NO",
        }
        for r in ia.requests(cases)
    }
    old = {ia.first.copy_key(r): {"text": "|".join(r["gold"])} for r in rows}
    for arm in ("full", "implied", "only", "focus", "named"):
        counts, metrics = ia.panel(rows, arm, new, old)
        assert counts["agreement_correct"] == counts["decisive_correct"] == 58
        assert counts["invalid"] == 0 and np.all(metrics["decisive"] == 1)
        assert counts["exact"] == (232 if arm in ("named", "implied") else None)
    new[ia.key(rows[0], "implied")]["text"] = "3 | 3"
    counts, metrics = ia.panel(rows, "implied", new, old)
    assert counts["invalid"] == 1 and counts["decisive_correct"] == 57
    assert metrics["decisive"][0] == 0.5 and metrics["coverage"][0] == 7 / 8


def test_position_additivity(panel):
    from centered_edges import contrast

    # Each named column has a different contribution at each of three positions.
    score = np.random.default_rng(123).normal(size=(29, 3, 3))

    def margins(target):
        j, k = [i for i in range(3) if i != target]
        return np.column_stack(
            [
                score[:, 0, target] + score[:, 1, x] + score[:, 2, y]
                for x, y in ((j, k), (k, j))
            ]
        )

    data = [margins(i) for i in (1, 0, 2)]
    assert np.allclose(contrast(*data)["residual"], 0)
    data[0][5, 1] += 2
    assert contrast(*data)["residual"][5] == pytest.approx(-2)


def test_row_order_reversal_diagnostic(panel):
    ia, cases = panel
    rows = ia.original(cases)
    # Synthetic answers preserve name order in the claim, ignoring row order.
    answers = {
        ia.key(r, "implied"): {
            "text": "|".join(r["gold"][::-1] if r["claim_row"] else r["gold"])
        }
        for r in rows
    }
    draws = np.random.default_rng(1105).integers(len(cases), size=(100, len(cases)))
    table = ia.ordering(rows, answers, {}, "implied", draws)
    assert table["correct_to_reversed"] == table["pairs"] == 232
    assert table["reversed_to_correct"] == table["reversed_first"] == 0
    assert table["reversed_delta"] == 1 and table["correct_delta"] == -1


def test_isolation_reference_tables(panel, tmp_path):
    ia, _ = panel
    base = ia.first.DOC.parent / "isolation"
    ia.analyse(base / "observations", tmp_path)
    for f in (base / "results").glob("*.csv"):
        assert f.read_bytes() == (tmp_path / f.name).read_bytes()
