"""Record the observed end of an interrupted attempt without fabricating a finish."""

import argparse
from datetime import datetime

from common import BASE, digest, json_read, now, put
from roster import ROOT, VERSION
from seal import check


def capture(log):
    path = BASE / "runtime" / log
    if not path.is_file() or not log.startswith(VERSION + "-") or path.name != log:
        raise ValueError("Missing attempt log")
    msg = path.read_text()
    if "RuntimeError: Paused at safe record boundary" not in msg or "AC and disk" not in msg:
        raise ValueError("Expected a safety stop")
    if path.with_suffix(".exit").read_text().strip() != "1":
        raise ValueError("Expected nonzero exit")
    pending = [
        p
        for p in sorted((ROOT / "runtime").glob("*.begin.json"))
        if not p.with_name(p.name.replace(".begin.", ".end.")).exists()
        and not p.with_name(p.name.replace(".begin.", ".interrupted.")).exists()
    ]
    if len(pending) != 1:
        raise ValueError("Exactly one open model attempt required")
    p = pending[0]
    b = json_read(p)
    assert b["seal"] == check() and log.startswith(f"{VERSION}-{b['stage']}-")
    calls = {}
    records = []
    for prefix in ("predictions", "repeat"):
        for f in sorted((ROOT / prefix / b["role"]).glob("*/*.json")):
            record = json_read(f)["data"]
            if record["time"] >= b["loaded"]:
                calls[str(f.relative_to(ROOT))] = digest(f)
                records.append(record)
    last = max(records, key=lambda r: r["time"])
    span = (
        datetime.fromisoformat(last["time"]) - datetime.fromisoformat(b["loaded"])
    ).total_seconds()
    audit = {
        "observed_at": now(),
        "log": log,
        "log_sha256": digest(path),
        "load_sha256": digest(p),
        "reason": "AC or disk safety stop",
        "last_record_utc": last["time"],
        "elapsed_through_last_s": span,
        "last_preflight_swapout_pages": last["power"]["swapout_pages"],
        "batches": calls,
    }
    put(p.with_name(p.name.replace(".begin.", ".interrupted.")), audit)
    print("Captured", len(calls), "batches through", last["time"], round(span, 2), "s")


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("log")
    capture(pa.parse_args().log)
