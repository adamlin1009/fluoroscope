"""Unlabelled fabricated fixtures only. Profile full warm blocks, never the signed evaluation."""

import gzip
import json
import math
from collections import Counter

from binding import WORK, X, NAMES, W, BASE_PANEL, must
from common import digest, json_read, put, now, sha
from slot_wire import fingerprint, same_tokens
from acquire import blocks, folder, implementation
from population import select_rows
from studies.review_or_resample.precision import project
import ledger

EARLY = "738e5f57cef99c8b6bb1b706a674690e9324069228504522526e95fae66b50e0"


def compare(m, data):
    """An RPC transport change must not change any recorded model token."""
    path = WORK / "private/technical" / EARLY / m
    if not path.exists():
        return None
    earlier = json_read(path / "complete.json")
    must(len(earlier["blocks"]) == len(data), "Changed block count")
    for i, block in enumerate(data):
        b = (path / f"block-{i:03}.json.gz").read_bytes()
        old = json.loads(gzip.decompress(b))["body"]
        must(
            sha(b) == earlier["blocks"][i] and old["inputs"] == block["inputs"],
            "Changed technical stimuli",
        )
        must(same_tokens(old["entries"]) == same_tokens(block["entries"]), "Earlier result differs")
    return digest(path / "complete.json")


def profile(m):
    root = folder("technical", m)
    receipt = json_read(root / "verified.json")
    note = json_read(root / "complete.json")
    launches = [json_read(p) for p in root.glob("launch-*.json")]
    images = {r["image"] for r in launches}
    must(len(images) == 1 and receipt["items"] == 130, "Fixture requirements")
    data = list(blocks("technical", m))
    early = compare(m, data)
    first, warm = data
    hist = [0] * 7
    timings = Counter()
    times = Counter()
    clocks = Counter()
    greedy = {}
    count = 0
    for block in data:
        for entry in block["entries"]:
            if m in W:
                votes = [entry["calls"][f"w{i}"]["vote"] for i in range(6)]
                if None not in votes:
                    hist[sum(votes)] += 1
            for call in entry["calls"].values():
                for a in call["attempts"]:
                    if not a["sample"]:
                        k = a["input_hash"]
                        count += int(k in greedy)
                        must(
                            greedy.setdefault(k, a["output_ids"]) == a["output_ids"],
                            "Nondeterministic reader",
                        )
        if block is first:
            continue
        for entry in block["entries"]:
            for c in entry["calls"].values():
                timings["chains"] += 1
                timings["invalid"] += int(c["vote"] is None)
                timings["layout"] += int(c["layout"] is not None)
                timings["retry"] += len(c["attempts"]) - 1
                timings["forced"] += len(c["extra"])
                timings["missing_after_recovery"] += int(c["second"] is None)
                for a in c["attempts"] + c["extra"]:
                    clocks[a["clock"]] += 1
                    for f in ("input_tokens", "output_tokens", "cached"):
                        timings[f] += a[f]
                    timings["attempts"] += 1
        for wave in block["waves"]:
            times[wave["kind"]] += wave["seconds"]
    elapsed = warm["elapsed_s"]
    must(len(warm["entries"]) == 128 and 0 < sum(times.values()) <= elapsed, "Timing")
    return dict(
        receipt=receipt,
        earlier=early,
        technical_tokens_unchanged=bool(early),
        env=fingerprint(note["env"]),
        image=images.pop(),
        hist=hist if m in W else None,
        greedy_repeats=count,
        peak_bytes=note["gpu_peak"],
        worker_s=note["elapsed_s"],
        start_s=note["startup_s"],
        load_s=note["loaded_s"],
        forced_paths=note.get("forced_paths"),
        warm=dict(
            timings,
            clocks=dict(clocks),
            wall_s=elapsed,
            wave_s=dict(times),
            chains_s=timings["chains"] / elapsed,
            output_tokens_s=timings["output_tokens"] / elapsed,
            avg_logical_input=timings["input_tokens"] / timings["attempts"],
        ),
    )


def proposal(metrics, spec, n):
    """Headroom for a different task mix and less effective caching in separate probe passes."""
    t = spec["inputs"]
    extra = n["stints"] * 3
    requests = {}
    for m in NAMES:
        requests[m] = (
            t * 6 if m in W else (13 * t + extra if m in BASE_PANEL else t + 12 * spec["phi"])
        )
    requests.update({m + "_probe": t for m in W})
    projected = {}
    for task, qty in requests.items():
        model = task.split("_")[0]
        warm = metrics[model]["warm"]
        observed = qty / warm["chains_s"]
        # The separate one-draw probe cannot reuse the six original prefills.
        factor = 3.0 if task.endswith("_probe") else (1.8 if model in W else 1.65)
        padded = observed * factor + 360
        limit = min(9100, max(700, math.ceil(padded / 100) * 100))
        must(padded <= limit, "Revisit independent cutoff for long job")
        projected[task] = dict(
            logical=qty,
            warm_s=observed,
            factor=factor,
            limit=limit,
            modeled_usd=ledger.price("L40S", observed + 160),
            reserved_usd=ledger.price("L40S", limit + 265),
        )
    # Allow two writer dispatches combined into one app, the two probes in one,
    # a single group of readers and one additional build for operational slack.
    return dict(
        total=sum(requests.values()),
        core=sum(v for k, v in requests.items() if k in NAMES) - n["stints"] * 3,
        anchor_checks=n["stints"] * 3,
        by_job=projected,
        modeled_usd=sum(r["modeled_usd"] for r in projected.values())
        + 4 * ledger.price("build", 60),
        reserve_usd=sum(r["reserved_usd"] for r in projected.values())
        + 4 * ledger.price("build", 1800),
    )


def main():
    met = ledger.meter(True)
    costs = ledger.calc(ledger.rows(), met)
    metrics = {m: profile(m) for m in NAMES}
    proof = json_read(X / "checks/eligibility.json")
    choices = {}
    for percent, spec in proof["tier_projections"].items():
        _, _, n, _ = select_rows(int(percent))
        choices[percent] = proposal(metrics, spec, n)
        bill = choices[percent]
        print(
            percent,
            bill["total"],
            round(bill["modeled_usd"], 3),
            round(bill["reserve_usd"], 3),
            flush=True,
        )
    fits = [int(p) for p, b in choices.items() if b["reserve_usd"] + costs < ledger.LIMIT]
    must(bool(fits), "No feasible tier")
    tier = max(fits)
    print(
        "tier",
        tier,
        "base with reserve",
        round(costs, 4),
        {k: v["limit"] for k, v in choices[str(tier)]["by_job"].items()},
    )
    _, _, n, _ = select_rows(tier)
    env = {m: json_read(folder("technical", m) / "complete.json")["env"] for m in NAMES}
    envs = {fingerprint(e): e for e in env.values()}
    images = {stats["image"] for stats in metrics.values()}
    must(len(images) == 1, "Multiple serving images")
    report = dict(
        created=now(),
        tier=tier,
        metrics=metrics,
        deploy=implementation(),
        image=images.pop(),
        environment={m: fingerprint(e) for m, e in env.items()},
        environments=envs,
        tiers=choices,
        base_with_holds=costs,
        ceiling=ledger.LIMIT,
        reserved_non_compute=ledger.HOLD,
        model_usd_s=ledger.RATE,
        provider={
            k: met[k] for k in ("as_of", "gross", "billed", "credit", "app_usd", "resources")
        },
    )
    put(X / "checks/benchmark.json", report)
    put(X / "checks/precision.json", project(n, {m: metrics[m]["hist"] for m in W}))


if __name__ == "__main__":
    main()
