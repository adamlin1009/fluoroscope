"""Merge complementary score archives, replay paired estimates and render the figure."""

from pathlib import Path
from tempfile import TemporaryDirectory

import wording
from audit_ensemble import audit
from ensemble_analysis import CASES, analyze
from order_report import repeats
from plot_ensemble import plot
from wording_report import _csv, performance

ORDER_PIN = "148f2f0d5a21979986f3b91d79a3d9a0f060e31689bd9550f7ee9f75a9b036fb"


def combine(selected, remaining):
    first = {r["case"] for r in selected}
    second = {r["case"] for r in remaining}
    if (
        len(first) != 103
        or len(second) != 97
        or first & second
        or first | second != set(CASES)
        or any(not r["position"] for r in selected)
        or any(r["position"] for r in remaining)
    ):
        raise ValueError("Expected distinct selected and remaining panels")
    return selected + remaining


def check_compatibility(previous, current):
    for key in ("parent", "model", "revision", "weights", "adapters", "order"):
        if previous[key] != current[key]:
            raise ValueError(f"Mismatch across scoring runs for {key}")
    for name in ("scripts/ensemble_analysis.py", "scripts/audit_ensemble.py"):
        if wording.io.sha(Path(name)) != current["sources"][name]:
            raise ValueError(f"Different analysis source {name}")


def complete_panel(remaining, pin):
    _, current, _, _ = wording.checked(wording.io.ROOT / "ensemble-v1", pin)
    root = wording.io.ROOT / "order-v1"
    _, plan, _, groups = wording.checked(root, ORDER_PIN)
    check_compatibility(plan, current)
    selected, checks, _ = wording.verified(root, plan, ORDER_PIN, groups)
    if checks:
        raise ValueError("Unexpected direct checks")
    return combine(selected, remaining)


def report(data, checks, info, parent, out: Path):
    if checks or out.exists():
        raise ValueError("Expected only table judgments and a new output directory")
    merged = complete_panel(data, info["plan"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "results"
        analyze(merged, stage)
        audit(merged, stage)
        identities = list(repeats(data, parent, expected=388))
        if len(identities) != 25:
            raise ValueError("Need the wording archive for the base identity check")
        _csv(stage / "repeats.csv", identities)
        _csv(stage / "performance.csv", list(performance(info["fits"])))
        plot(stage / "effects.csv", stage)
        stage.rename(out)
    print("Verified 120,000 scores and all paired estimates.")
    print(
        "9,700 new repeats.",
        sum(row["changed_margins"] for row in identities),
        "changed margins and",
        sum(row["changed_verdicts"] for row in identities),
        "changed verdicts.",
    )
