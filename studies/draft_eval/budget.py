"""Bounded costs in USD before credits. Conservatively retain interrupted reservations."""

import fcntl
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from uuid import uuid4

from study import WORK, must
from common import json_read, now, put

CEILING = 25.0
# Up to 75 GiB for 72 h at $0.09/GiB-month, transfer reserve and extra slack.
HOLD = 1.25
TAIL = 60
# Charge upper *limits*, including CPU burst and host memory, for every paid second.
RATES = {
    "L40S": 0.000553 + 4 * 0.0000131 + 48 * 0.00000222,
    "H100": 0.001192 + 4 * 0.0000131 + 48 * 0.00000222,
    "prepare": 3 * 0.0000131 + 8 * 0.00000222,
    "build": 8 * 0.0000131 + 32 * 0.00000222,
}
LEDGER = WORK / "cost"


@contextmanager
def locked():
    LEDGER.mkdir(parents=True, exist_ok=True)
    with (LEDGER / "access.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def rows():
    items = []
    for f in sorted(LEDGER.glob("*.reservation.json")):
        r = json_read(f)
        actual = f.with_name(r["id"] + ".account.json")
        charge = json_read(actual) if actual.exists() else {}
        items.append(dict(**r, **charge, accounted=charge.get("estimate", r["max_usd"])))
    return items


def total():
    # Always reserve open attempts in full. Older provider readings must never
    # absorb a new dispatch, even when they exceed the earlier estimate.
    unclosed = HOLD
    settled = {}
    for r in rows():
        if "estimate" not in r:
            unclosed += r["max_usd"]
        else:
            app = r["metadata"].get("app", r["id"])
            settled[app] = settled.get(app, 0) + r["estimate"]
    for p in LEDGER.glob("*.provider.json"):
        for app, amount in json_read(p)["apps"].items():
            settled[app] = max(settled.get(app, 0), amount)
    return unclosed + sum(settled.values())


def quote(kind, seconds):
    return (seconds + TAIL) * RATES[kind]


@contextmanager
def provision(kind, name, seconds):
    must(0 < seconds <= 7200, "Window exceeds policy")
    with locked():
        r = {
            "id": uuid4().hex,
            "kind": kind,
            "name": name,
            "window_s": seconds,
            "started": now(),
            "cutoff": time.time() + seconds,
            "max_usd": quote(kind, seconds),
        }
        must(total() + r["max_usd"] < CEILING, "Insufficient unreserved budget")
        must(
            sum(k["kind"] == kind and k["name"] == name for k in rows()) < 3,
            "Two recovery attempts exhausted",
        )
        must(
            not any(
                k["name"] == name and "estimate" not in k and k["cutoff"] > time.time()
                for k in rows()
            ),
            "Unresolved job",
        )
        put(LEDGER / (r["id"] + ".reservation.json"), r)
    started = time.monotonic()
    receipt = {}
    try:
        yield r, receipt
    except BaseException:
        # Uncertain cloud termination is charged at the full reserved window.
        raise
    else:
        duration = time.monotonic() - started
        settled = {
            "ended": now(),
            "elapsed_s": duration,
            "estimate": quote(kind, duration),
            "metadata": receipt,
        }
        with locked():
            put(LEDGER / (r["id"] + ".account.json"), settled)
            must(total() < CEILING, "Cost limit reached")
        print("Budget including reserves", round(total(), 3), "USD", flush=True)


def report():
    from modal import Workspace

    tagged = {r["metadata"].get("app") for r in rows() if "metadata" in r}
    tagged.discard(None)
    for f in LEDGER.glob("*.app.json"):
        tagged.add(json_read(f)["app"])
    data = Workspace.from_context().billing.report(start=datetime(2026, 12, 27, tzinfo=UTC))
    by_id = {}
    for x in data:
        if x.object_id in tagged:
            by_id[x.object_id] = by_id.get(x.object_id, 0) + float(x.cost)
    measured = {"billed": sum(by_id.values()), "apps": by_id, "as_of": now()}
    with locked():
        put(LEDGER / (uuid4().hex + ".provider.json"), measured)
    print(
        "Provider to date", round(measured["billed"], 4), "USD. Reserved total", round(total(), 3)
    )


if __name__ == "__main__":
    report()
