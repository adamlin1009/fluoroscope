"""Pilot stage runner. One process per model. No full-evaluation mode or labels."""

import argparse
import fcntl
import shutil
import subprocess
import sys
import time
from collections import Counter

import diagnosis
from common import MODELS, READERS, TASKS, TINY, N, digest, encode, json_read, now, put, sha
from prompts import LIMIT, MAX_NEW, render
from roster import (
    PUBLIC,
    ROOT,
    draft_records,
    inputs,
    make_requests,
    output,
    projected,
    queue,
    readout,
    signed_write,
    verify_call,
)
from seal import check


def power():
    result = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    pages = subprocess.check_output(["vm_stat"], text=True)
    return {
        "ac": "'AC Power'" in result,
        "free_disk": shutil.disk_usage(ROOT if ROOT.exists() else ROOT.parent).free,
        "swapout_pages": int(
            next(s for s in pages.splitlines() if s.startswith("Swapouts:")).split()[-1].strip(".")
        ),
    }


def supply():
    state = power()
    if not state["ac"] or state["free_disk"] < 10 * 1024**3:
        raise RuntimeError(f"Paused at safe record boundary. Check AC and disk. {state}")
    return state


def stamp():
    return now().replace(":", "-").replace(".", "-")


def batch(model, role, stage, lo, hi):
    from engine import Engine, technical

    frozen = check()
    roster = inputs()
    prefix = ROOT / "runtime" / f"{stamp()}-{stage}-{role}"
    timed = stamp()
    sysinfo = supply()
    engine = Engine(model)
    put(
        prefix.with_suffix(".begin.json"),
        {
            "launched": timed,
            "loaded": now(),
            "stage": stage,
            "role": role,
            "seal": frozen,
            "device": engine.info,
            "power": sysinfo,
        },
    )
    tic = time.perf_counter()
    count = 0
    print(now(), stage, role, "begin", flush=True)
    for t, i in queue(model, lo, hi):
        row = roster[t, i]
        req = make_requests(row, model, role, None if role == "qwen" else draft_records(t, i))
        for repeat in (False, True) if i == 0 else (False,):
            path = output(role, t, i, repeat)
            if path.exists():
                result = readout(role, t, i, repeat)
            else:
                state = supply()
                if state["swapout_pages"] - sysinfo["swapout_pages"] > 131072:
                    raise RuntimeError(
                        "Pause to investigate new system-wide swap activity (>2 GiB)"
                    )
                if req:
                    result = engine.batch(row["id"], req, role == "qwen", cold=role == "pooled")
                else:
                    result = {
                        "id": row["id"],
                        "model": model,
                        "calls": {},
                        "request_order": [],
                        "wall_s": 0,
                        "time": now(),
                        "defer": "missing draft",
                    }
                result.update(role=role, freeze=frozen, task=t, index=i, repeat=repeat, power=state)
                signed_write(path, result)
            assert (
                result["id"],
                result["model"],
                result["index"],
                result["task"],
                result["repeat"],
            ) == (row["id"], model, i, t, repeat)
            verify_call(result, req, role == "qwen")
            for c in result["calls"].values():
                for a in c["attempts"]:
                    actual = render(engine.tok, a["message"])
                    assert (
                        len(actual) == a["input_tokens"] and sha(encode(actual)) == a["input_hash"]
                    )
                    assert len(actual) + MAX_NEW <= LIMIT
                    if model == "gemma" and len(actual) + MAX_NEW > 4096:
                        raise ValueError("Local attention safety margin")
                    stop = a["output_ids"][-1] in engine.stop
                    assert stop == a["eos"]
                    assert (
                        engine.tok.decode(
                            a["output_ids"][:-1] if stop else a["output_ids"],
                            skip_special_tokens=False,
                        )
                        == a["text"]
                    )
            if repeat:
                original = readout(role, t, i)["calls"]
                if any(technical(original[k]) != technical(v) for k, v in result["calls"].items()):
                    raise RuntimeError(f"Failed token repeat on {role}/{t}")
        count += 1
        if count <= 2 or count % 8 == 0 or count == 2 * (hi - lo):
            print(
                now(),
                stage,
                role,
                count,
                "/",
                2 * (hi - lo),
                "elapsed",
                round(time.perf_counter() - tic, 1),
                "s",
                "resource",
                round(result.get("metal_peak", 0) / 1024**3, 2),
                "GiB peak",
                flush=True,
            )
    put(
        prefix.with_suffix(".end.json"),
        {
            "stage": stage,
            "role": role,
            "records": count,
            "completed": now(),
            "duration_s": time.perf_counter() - tic,
            "power": power(),
        },
    )
    print(now(), stage, role, "done", flush=True)


def worker(task, lo, hi, stage):
    model = task
    if task == "pooled":
        from size_and_choose import verify_choice

        model = verify_choice()
    batch(model, task, stage, lo, hi)


def validate(stage):
    """Check coverage and deterministic repeats. Do not join outcomes."""
    from design import valid

    roster = inputs()
    n = TINY if stage == "tiny" else N
    roles = ("pooled",) if stage == "pooled" else MODELS
    frozen = check()
    stats = {}
    ledger = {}
    for t in TASKS:
        counts = Counter()
        projected_rows = []
        for i in range(n):
            for role in roles:
                r = readout(role, t, i)
                if role == "pooled":
                    from size_and_choose import verify_choice

                    assert r["model"] == verify_choice()
                req = make_requests(
                    roster[t, i], r["model"], role, None if role == "qwen" else draft_records(t, i)
                )
                assert r["id"] == roster[t, i]["id"]
                verify_call(r, req, role == "qwen")
                ledger[f"{role}/{t}/{i}"] = digest(output(role, t, i))
                if i == 0:
                    other = readout(role, t, i, True)
                    verify_call(other, req, role == "qwen")

                    def signature(rec):
                        return {
                            k: [
                                (a["input_hash"], a["seed"], a["output_ids"]) for a in v["attempts"]
                            ]
                            for k, v in rec["calls"].items()
                        }

                    if signature(r) != signature(other):
                        raise ValueError("Failed repetition")
                    counts["repeated_calls"] += len(req)
                    ledger[f"repeat/{role}/{t}/{i}"] = digest(output(role, t, i, True))
                for c in r["calls"].values():
                    counts["calls"] += 1
                    counts["repairs"] += len(c["attempts"]) - 1
                    counts["layout_repairs"] += int(bool(c.get("layout")))
                    if c["vote"] is None:
                        counts[f"invalid_{role}"] += 1
            if stage != "pooled":
                q = projected(t, i, roster[t, i])
                projected_rows.append(q)
                counts["incomplete"] += int(any(None in row for row in q["votes"]))
                counts["invalid_advice_pairs"] += int(
                    any(
                        readout(name, t, i)["calls"][k]["vote"] is None
                        for name in READERS
                        for k in ("yes", "no")
                    )
                )
        if projected_rows:
            valid(projected_rows)
        stats[t] = dict(items=n, **counts)
    receipt = {
        "freeze": frozen,
        "stats": stats,
        "ledger_sha256": sha(encode(ledger)),
        "review_required": any(c.get("incomplete", 0) * 100 > n for c in stats.values()),
    }
    return receipt


def run(stage):
    check()
    ROOT.mkdir(exist_ok=True, parents=True)
    with open(ROOT / "local.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt_path = PUBLIC / (stage + ".json")
        if receipt_path.exists():
            old = json_read(receipt_path)
            if old != validate(stage):
                raise RuntimeError("Stage no longer matches the sealed receipt.")
            diagnosis.require(stage, old)
            print("Already complete. Verified all records without reloading a model.", stage)
            return
        if stage == "rest":
            small = json_read(PUBLIC / "tiny.json")
            if small != validate("tiny"):
                raise RuntimeError("Check the technical cohort first")
            diagnosis.require("tiny", small)
        if stage == "pooled":
            from size_and_choose import verify_choice

            verify_choice()
        _lo, _hi = {"tiny": (0, TINY), "rest": (TINY, N), "pooled": (0, N)}[stage]
        for role in ("pooled",) if stage == "pooled" else MODELS:
            subprocess.run([sys.executable, "-u", __file__, stage, "--worker", role], check=True)
        receipt = validate(stage)
        put(PUBLIC / (stage + ".json"), receipt)
        print(encode(receipt), flush=True)
        if receipt["review_required"]:
            raise RuntimeError(
                "More than 1% incomplete natural grids. Inspect format failures before any expansion."
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["tiny", "rest", "pooled"])
    p.add_argument("--worker", choices=[*MODELS, "pooled"])
    args = p.parse_args()
    if args.worker:
        if (args.stage == "pooled") != (args.worker == "pooled"):
            raise ValueError("Stage mismatch")
        if args.stage == "rest":
            small = json_read(PUBLIC / "tiny.json")
            diagnosis.require("tiny", small)
            if small != validate("tiny"):
                raise ValueError("Technical gate failed")
        a, b = {"tiny": (0, TINY), "rest": (TINY, N), "pooled": (0, N)}[args.stage]
        worker(args.worker, a, b, args.stage)
    else:
        run(args.stage)
