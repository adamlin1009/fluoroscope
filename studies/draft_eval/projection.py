"""Local blind projection and job accounting. No reference file access."""

from collections import Counter
from itertools import combinations
from math import fsum

from study import MODELS, WORK, must, sources
from common import READERS, TASKS, digest, json_read, lines
from audits.cost_oracle import chain
from policies import work
from diagnostics import conflicting
from collect import read_blocks, folder, load

SLOTS = (0, 1, 2)
PRIVATE = WORK / "private/evaluation"
CATEGORIES = ("identical", "same_verdict", "different_verdicts", "missing_writer")


def row_for(source, entries):
    """Audit dispatch eligibility, positional meaning and attempt costs independently of request order."""
    uid = source["id"]
    must(set(source) == {"id", "group", "task"} and set(entries) == set(MODELS), "Identity")
    for r in entries.values():
        must(set(r) == {"id", "order", "calls"} and r["id"] == uid, "Misaligned role")
        must(sorted(r["order"]) == sorted(r["calls"]), "Order mismatch")
    c = {m: v["calls"] for m, v in entries.items()}
    must(set(c["qwen"]) == {"w0", "w1", "w2"}, "Missing writer")
    active = [c["qwen"][f"w{j}"] for j in SLOTS]
    texts = [call["delivered"] for call in active]
    drafts = [call["vote"] for call in active]
    valid = None not in drafts
    calls = dict(c["qwen"])
    slots = {f"d{j}" for j in SLOTS if drafts[j] is not None}
    for i, role in enumerate(READERS):
        expected = slots | {"no", "yes", "blind"}
        if role == "gemma" and valid:
            expected.add("pooled")
        must(set(c[role]) == expected, "Omitted or extra review")
        calls.update({key if key == "pooled" else f"{i}.{key}": v for key, v in c[role].items()})
        active.extend(c[role][k] for k in slots)
    for call in calls.values():
        v = call["vote"]
        must((v is None) == (call["delivered"] is None), "Missing verdict")
        must(v is None or (type(v) is int and v in (0, 1)), "Invalid verdict")
    row = dict(
        id=uid,
        group=source["group"],
        drafts=drafts,
        votes=[[c[m].get(f"d{j}", {}).get("vote") for j in SLOTS] for m in READERS],
        blind=[c[m]["blind"]["vote"] for m in READERS],
        signals=[[c[m][k]["vote"] for k in ("no", "yes")] for m in READERS],
        pooled=c["gemma"].get("pooled", {}).get("vote"),
    )
    cost = {k: work(v) for k, v in calls.items()}
    must(cost == {k: chain(v) for k, v in calls.items()}, "Discrepant request costs")
    count = len(set(texts)) if valid else None
    kind = 3 if not valid else 2 if len(set(drafts)) > 1 else int(count > 1)
    duplicates = changed = flips = 0
    for j, k in combinations(SLOTS, 2):
        if texts[j] is None or texts[j] != texts[k]:
            continue
        for m in READERS:
            a, b = c[m][f"d{j}"], c[m][f"d{k}"]
            must(
                a["attempts"][0]["input_hash"] == b["attempts"][0]["input_hash"],
                "Inconsistent identical stimulus",
            )
            duplicates += 1
            changed += int(
                [u["output_ids"] for u in a["attempts"]] != [u["output_ids"] for u in b["attempts"]]
            )
            flips += int(a["vote"] != b["vote"])
    meta = dict(
        duplicate_comparisons=duplicates,
        chains_different=changed,
        votes_different=flips,
        category=CATEGORIES[kind],
        unique=count,
        natural_retries=sum(len(x["attempts"]) - 1 for x in active),
        natural_layouts=sum(x["layout"] is not None for x in active),
        conflicts=sum(conflicting(x["delivered"] or "") for x in active),
        complete=len(active) == 12 and all(x["vote"] is not None for x in active),
    )
    return row, dict(id=uid, work=cost, meta=meta)


def paths(task):
    must(task in TASKS, "Unknown task")
    return tuple(PRIVATE / (task + "." + kind + ".jsonl") for kind in ("blind", "work"))


def project():
    rows = sources("evaluation")
    records = {m: load("evaluation", m) for m in MODELS}
    uids = {s["id"] for group in rows.values() for s in group}
    must(all(set(v) == uids for v in records.values()), "Unexpected response roster")
    out = {}
    for task, group in rows.items():
        results = [row_for(s, {m: r[s["id"]] for m, r in records.items()}) for s in group]
        raw, extra = zip(*results, strict=True)
        b, w = paths(task)
        lines(b, raw)
        lines(w, extra)
        out[task] = dict(
            n=len(raw),
            ballots=digest(b),
            work=digest(w),
            complete=sum(u["meta"]["complete"] for u in extra),
            categories=dict(Counter(u["meta"]["category"] for u in extra)),
        )
    return out


def workload(records):
    calls = [c for r in records for c in r["calls"].values()]
    attempts = [a for c in calls for a in c["attempts"]]
    return dict(
        requests=len(calls),
        retries=len(attempts) - len(calls),
        attempts=len(attempts),
        invalid=sum(c["vote"] is None for c in calls),
        layouts=sum(bool(c["layout"]) for c in calls),
        input=sum(a["input_tokens"] for a in attempts),
        generated=sum(a["output_tokens"] for a in attempts),
        cached=sum(a["cached"] for a in attempts),
        clocks=dict(Counter(a["clock"] for a in attempts)),
    )


def attempts(model, image):
    """Reconcile immutable job returns against launch and reservation records.

    A timeout may leave blocks on the volume without a host receipt. Keep
    that whole reservation, explicitly separating unmeasured time.
    """
    import budget
    from wire import fingerprint

    folder_ = folder("evaluation", model)
    final = json_read(folder_ / "complete.json")
    job = json_read(folder_ / "job.json")
    key = f"evaluation-{model}-{fingerprint(job)[:12]}"
    launches = {f.stem[7:]: f for f in folder_.glob("launch-*.json")}
    returns = {f.stem[7:]: f for f in folder_.glob("return-*.json")}
    must(1 <= len(launches) <= 3 and returns.keys() <= launches.keys(), "Unexpected return file")
    logs = []
    complete = 0
    for code, path in sorted(launches.items()):
        r = budget.LEDGER / (code + ".reservation.json")
        a = budget.LEDGER / (code + ".account.json")
        launch = json_read(path)
        reserve = json_read(r)
        must(
            reserve["id"] == code
            and reserve["name"] == key
            and reserve["kind"] == "L40S"
            and launch["image"] == image
            and launch["model"] == model
            and launch["phase"] == "evaluation",
            "Launch ledger mismatch",
        )
        log = dict(launch=digest(path), reservation=digest(r), max_usd=reserve["max_usd"])
        if code in returns:
            response = json_read(returns[code])["receipt"]
            must(
                response["env"] == final["env"]
                and response["blocks"] == final["blocks"][: len(response["blocks"])],
                "Resume divergence",
            )
            if response["complete"]:
                must(response == final, "Inconsistent final return")
                complete += 1
            log.update(
                response=digest(returns[code]),
                worker_s=response["elapsed_s"],
                load_s=response["loaded_s"],
                startup_s=response["startup_s"],
                complete=response["complete"],
            )
        if a.exists():
            account = json_read(a)
            must(
                code in returns
                and all(account["metadata"][k] == v for k, v in launch.items() if k != "started"),
                "Cost mismatch",
            )
            log.update(
                account=digest(a),
                charged_estimate_usd=account["estimate"],
                client_s=account["elapsed_s"],
            )
        else:
            log.update(charged_estimate_usd=reserve["max_usd"])
        logs.append(log)
    must(complete == 1, "Missing or repeated completion")
    return logs


def acquisition(image):
    from budget import RATES

    tasks = sources("evaluation")
    notes = {}
    for m in MODELS:
        path = folder("evaluation", m)
        receipt = json_read(path / "complete.json")
        blocks = list(read_blocks("evaluation", m))
        role = load("evaluation", m)
        waves = [v for b in blocks for v in b["waves"]]
        durations = [w["seconds"] for w in waves]
        extra = blocks[0]["repeat"]
        main = workload(role.values())
        must(
            main["attempts"]
            == sum(w["count"] for w in waves)
            == json_read(path / "verified.json")["attempts"],
            "Wrong attempt ledger",
        )
        must(
            main["requests"] == sum(len(r["calls"]) for b in blocks for r in b["entries"]),
            "Request ledger",
        )
        history = attempts(m, image)
        measured = fsum(o.get("worker_s", 0.0) for o in history)
        notes[m] = dict(
            history=history,
            measured_worker_s=measured,
            worker_returns_missing=sum("response" not in o for o in history),
            launches_estimate_usd=fsum(o["charged_estimate_usd"] for o in history),
            measured_worker_usd_at_limits=measured * RATES["L40S"],
            total=main,
            repeat=workload(extra),
            blocks=len(blocks),
            by_task={k: workload([role[s["id"]] for s in v]) for k, v in tasks.items()},
            last_worker_s=receipt["elapsed_s"],
            generation_s=fsum(durations),
            repeat_generation_s=fsum(w["seconds"] for w in blocks[0]["repeat_waves"]),
            generated_per_s=main["generated"] / fsum(durations),
            complete=digest(path / "complete.json"),
            receipt=digest(path / "verified.json"),
            last_load_s=receipt["loaded_s"],
            last_peak_gib=receipt["gpu_peak"] / 2**30,
            last_startup_s=receipt["startup_s"],
        )
    return notes
