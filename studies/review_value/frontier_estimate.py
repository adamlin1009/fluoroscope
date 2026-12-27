"""Planning arithmetic only. No client, network access, data or model responses.

Run from the repository root with python -m studies.review_value.frontier_estimate.
Rates are standard USD per million tokens checked 2026-12-27 UTC. See frontier.md.
"""

from dataclasses import dataclass
from decimal import Decimal

PAPERS = 2_000
FIXTURES = 40
RESERVE = Decimal("1.20")
MILLION = 1_000_000


@dataclass(frozen=True)
class Model:
    name: str
    input_rate: int
    output_rate: int


WRITERS = (Model("gpt-6.3-astra", 8, 40), Model("claude-opus-5-6", 4, 20))
READERS = (
    Model("gpt-6.2-sol", 2, 10),
    Model("claude-sonnet-5-6", 2, 10),
    Model("gemini-4-carbon", 4, 20),
)


@dataclass(frozen=True)
class Scenario:
    name: str
    prompt: int
    advice: int
    output: int
    input_factor: Decimal = Decimal(1)


PLAN = Scenario("Central", 1_200, 160, 512)
SCENARIOS = (
    Scenario("Short", 600, 80, 256),
    PLAN,
    Scenario("Long", 2_400, 320, 1_024),
    Scenario("Output limit", 1_200, 160, 2_048),
    Scenario("Limits and 25% input premium", 2_560, 512, 2_048, Decimal("1.25")),
)


@dataclass(frozen=True)
class Line:
    model: Model
    calls: int
    inputs: int
    outputs: int
    usd: Decimal


def ledger(scenario: Scenario, cases: int) -> list[Line]:
    """Collect six drafts per writer, read just the first three, share blind calls."""
    rows = []
    for model in (*WRITERS, *READERS):
        advised = 0 if model in WRITERS else 3 * len(WRITERS)
        calls = cases * ((6 if model in WRITERS else 1) + advised)
        inputs = calls * scenario.prompt + cases * advised * scenario.advice
        outputs = calls * scenario.output
        usd = (
            inputs * model.input_rate * scenario.input_factor + outputs * model.output_rate
        ) / MILLION
        rows.append(Line(model, calls, inputs, outputs, usd))
    return rows


def tables() -> str:
    """Markdown rows rounded only for display. The last stress row has no extra reserve."""
    lines = [
        "| Model ID | USD in/out per million | Requests | Input tokens | Output tokens | USD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in ledger(PLAN, PAPERS + FIXTURES):
        model = row.model
        lines.append(
            f"| `{model.name}` | {model.input_rate}/{model.output_rate} | {row.calls:,} | "
            f"{row.inputs:,} | {row.outputs:,} | {row.usd:,.2f} |"
        )
    lines.extend(
        [
            "",
            "| Scenario | Prompt + advice | Billed output | Study USD | Fixtures USD | Total USD |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for scenario in SCENARIOS:
        study = sum(row.usd for row in ledger(scenario, PAPERS))
        fixtures = sum(row.usd for row in ledger(scenario, FIXTURES))
        lines.append(
            f"| {scenario.name} | {scenario.prompt:,} + {scenario.advice:,} | "
            f"{scenario.output:,} | {study:,.2f} | {fixtures:,.2f} | {study + fixtures:,.2f} |"
        )
    base = sum(row.usd for row in ledger(PLAN, PAPERS + FIXTURES))
    staff = 2_400 * (6 + 2 * 4 + Decimal("0.20") * 5) / 60 * 40 + 40 * 75
    lines.append("")
    lines.append(
        f"Central API allowance with 20% reserve **USD {base * RESERVE:,.2f}**. "
        f"With illustrative staffing of USD {staff:,.2f}, "
        f"the combined planning figure is **USD {base * RESERVE + staff:,.2f}**."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(tables())
