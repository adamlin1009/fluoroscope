"""Private Modal reconciliation. Publish aggregate costs only. No new cloud jobs."""

from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4
import argparse
import sys

from modal import Workspace, Volume

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import budget
from common import digest, json_read, now, put
from study import must

START = datetime(2026, 12, 27, tzinfo=UTC)


def phase(name):
    if name.startswith(("gpu-evaluation", "evaluation-")):
        return "evaluation"
    if name.startswith(("gpu-bridge", "bridge-")):
        return "bridge"
    return "preparation"


def reconcile(publish):
    rows = sorted(budget.rows(), key=lambda x: x["started"])
    tasks = {r["metadata"]["app"]: phase(r["name"]) for r in rows if "app" in r.get("metadata", {})}
    for f in budget.LEDGER.glob("*.app.json"):
        code = f.name.split(".")[0]
        tasks[json_read(f)["app"]] = phase(
            json_read(budget.LEDGER / (code + ".reservation.json"))["name"]
        )
    # The SDK defaults to completed days. Ask through the *next* hourly boundary
    # to include the live hour and record an as-of estimate, never a final invoice.
    end = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    data = Workspace.from_context().billing.report(
        start=START, end=end, resolution="h", tag_names=["study"]
    )
    money = defaultdict(float)
    byresource = defaultdict(float)
    costs = defaultdict(float)
    for row in data:
        if row.object_id in tasks:
            money[row.object_id] += float(row.cost)
            costs[tasks[row.object_id]] += float(row.cost)
            for kind, price in row.cost_by_resource.items():
                byresource[kind] += float(price)
    measured = sum(money.values())
    stamp = now()
    with budget.locked():
        put(
            budget.LEDGER / (uuid4().hex + ".provider.json"),
            dict(billed=measured, apps=dict(money), as_of=stamp),
        )
    print(
        "Hour-to-date study IDs",
        len(money),
        "of",
        len(tasks),
        "USD",
        round(measured, 6),
        "including",
        dict(byresource),
    )
    print("Including unresolved limits and hold", round(budget.total(), 5))
    if not publish:
        return
    must((HERE / "predictions/joint.json").exists(), "Wait for verified predictions")
    totals = defaultdict(float)
    entries = []
    for r in rows:
        pending = "estimate" not in r
        if pending and r["cutoff"] >= datetime.now(UTC).timestamp():
            # A failed Modal client return may leave its budget reservation open.
            # Require a separately verified complete response, and still count the
            # entire allowance. Never convert that ceiling into a duration.
            checks = HERE / "predictions/checks.json"
            transport = json_read(HERE / "predictions/transport.json")
            expected = digest(budget.LEDGER / (r["id"] + ".reservation.json"))
            matches = [
                a
                for m, detail in json_read(checks)["charges"].items()
                for a in detail["history"]
                if a["reservation"] == expected
                and a.get("complete")
                and a["response"] == transport["roles"][m]["response"]
            ]
            must(len(matches) == 1 and transport["checks"] == digest(checks), "Open job")
        category = phase(r["name"])
        totals[category] += r["accounted"]
        entries.append(
            dict(
                started=r["started"],
                phase=category,
                kind=r["kind"],
                elapsed_s=r.get("elapsed_s"),
                allowance_s=r["window_s"],
                full_reservation=pending,
                estimate_usd=r["accounted"],
            )
        )
    volumes = {}
    for name in ("fluoroscope-draft-review-bf16-v1", "fluoroscope-draft-predictions-v1"):
        files = list(Volume.from_name(name).iterdir("/", recursive=True))
        volumes[name] = dict(bytes=sum(f.size for f in files), entries=len(files))
    report = dict(
        as_of=stamp,
        apps=len(tasks),
        apps_with_usage=len(money),
        provider_usd=measured,
        provider_resources=dict(byresource),
        provider_by_phase=dict(costs),
        reservations_usd=budget.total(),
        separate_allowance=budget.HOLD,
        volumes=volumes,
        ceiling=budget.CEILING,
        time_estimate_by_phase=dict(totals),
        schedule=entries,
        verified_predictions=digest(HERE / "predictions/joint.json"),
    )
    put(HERE / "results/usage.json", report)
    print("Recorded usage through", stamp)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--publish", action="store_true")
    reconcile(cli.parse_args().publish)
