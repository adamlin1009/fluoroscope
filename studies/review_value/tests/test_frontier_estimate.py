"""Offline checks of the proposed frontier budget. No client or credentials needed."""

from decimal import Decimal
from pathlib import Path

from studies.review_value import frontier_estimate as estimate


def test_budget_by_call_type():
    """Independently sum the published per-call prices across six draws and shared blinds."""
    rows = estimate.ledger(estimate.PLAN, estimate.PAPERS + estimate.FIXTURES)
    assert sum(row.calls for row in rows) == 67_320
    assert sum(row.inputs for row in rows) == 86_659_200
    assert sum(row.outputs for row in rows) == 34_467_840
    drafter = (8 + 4) * 1200 + (40 + 20) * 512
    blind = (2 + 2 + 4) * 1200 + (10 + 10 + 20) * 512
    advised = blind + (2 + 2 + 4) * 160
    per_paper = Decimal(6 * drafter + blind + 6 * advised) / 1_000_000
    assert per_paper == Decimal("0.48896")
    assert sum(row.usd for row in rows) == per_paper * 2040
    assert sum(row.usd for row in rows) * estimate.RESERVE == Decimal("1196.97408")


def test_scenarios_and_deployment():
    costs = [
        sum(row.usd for row in estimate.ledger(scenario, 2040)) for scenario in estimate.SCENARIOS
    ]
    assert costs == list(
        map(Decimal, ["498.7392", "997.4784", "1994.9568", "3002.88", "3572.1216"])
    )
    writers = estimate.ledger(estimate.PLAN, 1000)[:2]
    advised_panel_per_thousand = Decimal(1360 * 8 + 512 * 40) / 1000
    # Only the first three writer draws are deployed, then one panel on 10% of inputs.
    assert [row.usd / 2 + advised_panel_per_thousand / 10 for row in writers] == [
        Decimal("93.376"),
        Decimal("48.256"),
    ]


def test_document_matches_calculator():
    doc = Path(estimate.__file__).with_name("frontier.md").read_text(encoding="utf-8")
    assert doc.count(estimate.tables()) == 1
    assert "USD 93.38 per 1,000 Astra inputs or USD 48.26 per 1,000 Opus inputs" in doc
