"""Single local ledger across expansion and development replay. USD, before credits."""

import fcntl
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from binding import WORK, must
from common import put, json_read, now

BOOK = WORK / "ledger"
START = 9.88371479
LIMIT = 42.50
CHARGES = 20.0
HOLD = 1.50  # Storage over study window, transfers, metering lag
TAIL = 60
RATE = {
    "L40S": 0.000553 + 4 * 0.0000132 + 48 * 0.00000223,
    "prepare": 3 * 0.0000132 + 8 * 0.00000223,
    "build": 8 * 0.0000132 + 32 * 0.00000223,
}


@contextmanager
def locked():
    BOOK.mkdir(parents=True, exist_ok=True)
    with (BOOK / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def price(kind, secs):
    return (secs + TAIL) * RATE[kind]


def rows():
    out = []
    for p in sorted(BOOK.glob("*.start.json")):
        stem = p.name.split(".")[0]
        app, stop = [BOOK / f"{stem}.{k}.json" for k in ("app", "end")]
        r = json_read(p)
        if app.exists():
            r["app"] = json_read(app)["app"]
        if stop.exists():
            r.update(json_read(stop))
        out.append(r)
    return sorted(out, key=lambda r: r["started"])


def calc(ledger, report):
    # Keep each unacknowledged reservation in full. Sum metered usage per app
    # only once, taking the larger of that and all its modeled reservations.
    ceiling_by_app = defaultdict(float)
    pending = 0.0
    for r in ledger:
        if "estimate" not in r:
            pending += r["max"]
        ceiling_by_app[r.get("app", r["id"])] += r.get("estimate", r["max"])
    known = 0.0
    for k, v in report.get("apps", {}).items():
        if k in ceiling_by_app:
            known += v
            ceiling_by_app[k] = max(ceiling_by_app[k], v)
    # Meter and application report may update asynchronously. Preserve any gross
    # outside these known app IDs, including concurrent jobs and storage.
    other = max(START, report["gross"] - known)
    return HOLD + max(other + sum(ceiling_by_app.values()), report["gross"] + pending)


def latest():
    return max(
        (json_read(p) for p in BOOK.glob("*.provider.json")), key=lambda a: a["as_of"], default={}
    )


def meter(report=False):
    from modal import Workspace

    b = Workspace.from_context().billing
    s = b.summary()
    d = dict(
        gross=float(s.metered_cost),
        billed=float(s.billed_cost),
        credit=-float(s.adjustments.get("Credits", 0)),
        as_of=now(),
    )
    must(s.start == datetime(2026, 12, 1, tzinfo=UTC), "Check for meter rollover")
    if report:
        apps = {r["app"] for r in rows() if "app" in r}
        by_id = defaultdict(float)
        resources = defaultdict(float)
        for item in b.report(
            start=datetime(2026, 12, 27, 4, tzinfo=UTC),
            end=datetime.now(UTC).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1),
            resolution="h",
            tag_names=["study"],
        ):
            if item.object_id not in apps:
                continue
            by_id[item.object_id] += float(item.cost)
            for resource, amount in item.cost_by_resource.items():
                resources[resource] += float(amount)
        d.update(
            apps=dict(by_id),
            resources=dict(resources),
            app_count=len(apps),
            app_usd=sum(by_id.values()),
            detail=now(),
        )
    with locked():
        prev = latest()
        if not report:
            d.update(
                {
                    k: prev[k]
                    for k in ("apps", "app_count", "resources", "app_usd", "detail")
                    if k in prev
                }
            )
        put(BOOK / (uuid4().hex + ".provider.json"), d)
    return d


def snapshot(detail=True):
    d = meter(detail)
    used = calc(rows(), d)
    print(
        "Meter gross",
        round(d["gross"], 6),
        "charged",
        d["billed"],
        "app actuals",
        round(d.get("app_usd", 0), 6),
        "with reserves",
        round(used, 4),
        "of",
        LIMIT,
        flush=True,
    )
    return used


@contextmanager
def reserve(kind, name, seconds, app=None, **extra):
    must(0 < seconds <= 9500, "Time limit")
    meter()
    with locked():
        d = latest()
        jobs = rows()
        worst = price(kind, seconds)
        used = calc(jobs, d)
        must(used + worst <= LIMIT, "Gross cumulative spending limit")
        uncovered = max(
            0.0, used + worst - d["gross"] - max(0, 30.0 - max(d["credit"], d["gross"]))
        )
        must(d["billed"] + uncovered <= CHARGES, "Net charge limit")
        same = [j for j in jobs if j["name"] == name]
        must(len(same) < 3, "Recovery cap")
        must(
            not any("estimate" not in j and j["cutoff"] > time.time() for j in same),
            "Unfinished attempt",
        )
        r = dict(
            id=uuid4().hex,
            name=name,
            kind=kind,
            started=now(),
            cutoff=time.time() + seconds,
            window=seconds,
            max=worst,
            **extra,
        )
        if app:
            r["app"] = app
        put(BOOK / (r["id"] + ".start.json"), r)
    start = time.monotonic()
    receipt = {}
    print("Reserved", name, round(worst, 3), "USD", flush=True)
    yield r, receipt
    elapsed = time.monotonic() - start
    with locked():
        put(
            BOOK / (r["id"] + ".end.json"),
            dict(ended=now(), estimate=price(kind, elapsed), client_s=elapsed, metadata=receipt),
        )
        must(calc(rows(), latest()) < LIMIT, "Exhausted")
    print("Settled", name, round(elapsed, 1), "s", flush=True)


@contextmanager
def application(app, name):
    import modal

    with ExitStack() as stack:
        with reserve("build", name, 1800) as (r, _):
            stack.enter_context(modal.enable_output())
            stack.enter_context(app.run())
            put(BOOK / (r["id"] + ".app.json"), dict(app=app.app_id))
        yield app


if __name__ == "__main__":
    snapshot()
