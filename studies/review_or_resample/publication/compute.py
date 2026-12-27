"""Reduce a read-only budget snapshot to resource and stage amounts.

This measures research acquisition. See the separate per-decision cost model.
No account, volume, app or job identifier leaves the private ledger.
"""

import argparse
from collections import defaultdict
import json
import math
import sys

from .evidence import V, X, close, load_file

ROLES = {"qwen", "olmo", "llama", "mistral", "phi", "gemma"}
STAGES = ("prepare", "replay", "technical", "writer", "reviewer", "perturbation")


def stage(r):
    if r["kind"] == "prepare":
        return "prepare"
    if r["name"] == "dev-replay":
        return "replay"
    if r["kind"] != "L40S" or r.get("model") not in ROLES:
        raise ValueError("Unrecognized job")
    if r["part"] == "evaluation":
        return "writer" if r["model"] in {"qwen", "olmo"} else "reviewer"
    return {"technical": "technical", "probe": "perturbation"}[r["part"]]


def reduce(jobs, report, replay, *, full=True):
    buckets = defaultdict(list)
    for record in jobs:
        if "app" not in record:
            raise ValueError("Incomplete job identity")
        buckets[record["app"]].append(record)
    target = {
        k: dict(
            applications=0,
            metered_usd=0.0,
            gpu_workers=0,
            reported_worker_s=0.0,
            pending_or_unavailable=0,
        )
        for k in STAGES
    }
    missing = 0
    for key, group in buckets.items():
        payload = [r for r in group if r["kind"] != "build"]
        phases = {stage(r) for r in payload}
        if len(phases) != 1:
            raise ValueError("Check overlapping billing scopes")
        b = target[phases.pop()]
        b["applications"] += 1
        if key in report["apps"]:
            b["metered_usd"] += report["apps"][key]
        else:
            missing += 1
        for r in payload:
            if r["kind"] == "L40S":
                b["gpu_workers"] += 1
                if r["name"] == "dev-replay":
                    # Recorded durable result, client return failed, reservation retained.
                    b["reported_worker_s"] += replay
                elif "worker" in r.get("metadata", {}):
                    b["reported_worker_s"] += r["metadata"]["worker"]
                else:
                    b["pending_or_unavailable"] += 1
    u = math.fsum(b["metered_usd"] for b in target.values())
    close(u, report["app_usd"], "Application accounting")
    close(math.fsum(report["resources"].values()), u, "Resource accounting", tol=1e-5)
    if full:
        if missing or not all(t["applications"] for t in target.values()):
            raise ValueError("Wait for app detail")
        if any(b["pending_or_unavailable"] for b in target.values()):
            raise ValueError("Resolve interrupted job before publishing")
        for t, minimum in (("writer", 2), ("reviewer", 4), ("perturbation", 2), ("replay", 1)):
            if target[t]["gpu_workers"] < minimum:
                raise ValueError("Missing worker")
    if not set(report["resources"]) <= {"CPU", "Memory", "L40S", "Network Egress", "Storage"}:
        raise ValueError("Inspect new resource category")
    return dict(
        by_stage=target,
        metered_applications_usd=u,
        by_resource_usd=report["resources"],
        missing_applications=missing,
        application_detail_utc=report["detail"],
    )


def snapshot(preview):
    sys.path.insert(0, str(X / "engine"))
    import ledger

    rows, raw = ledger.rows(), ledger.latest()
    workers = load_file(V / "whitebox/results/receipts.json")["worker"]
    d = reduce(rows, raw, workers["elapsed_s"], full=not preview)
    d.update(
        starting_meter_usd=ledger.START,
        gross_meter_usd=raw["gross"],
        billed_meter_usd=raw["billed"],
        period_meter_utc=raw["as_of"],
        project_cap_usd=ledger.LIMIT,
        guard_with_reserves_usd=ledger.calc(rows, raw),
        interpretation="Point-in-time provider metering before credits. Application detail can lag the workspace meter. GPU worker seconds include startup but omit application setup. Per-policy costs use separate recorded batch proxies.",
    )
    return d


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true")
    save = cli.parse_args().record
    record = snapshot(not save)
    serialized = json.dumps(record, sort_keys=True, indent=2, allow_nan=False)
    if save:
        path = X / "results/compute.json"
        if not (path.parent / "manifest.json").is_file():
            raise ValueError("No released results")
        with path.open("x") as stream:
            print(serialized, file=stream)
    print(serialized)
