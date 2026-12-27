"""Air-gapped batch dispatch, durable transfer and independent host-side verification."""

import argparse
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from shipment import send, remote_receipt

from binding import WORK, NAMES, deployed, tokenizer, models, must
from common import encode, digest, json_read, now, put, sha
from exp_device import checked_block, save_once
from slot_wire import fingerprint, batches, verify_wire, audit
import ledger
from fixtures import technical


def implementation():
    return fingerprint(deployed())


def folder(part, m):
    return WORK / "private" / part / implementation() / m


def prepare(part, m):
    if part == "technical":
        rows = technical(m)
        env = None
        ref = None
    else:
        from commitment import verify
        from scheduling import inputs

        study = verify()
        rows = inputs(part, m)
        env = study["environment"][m]
        ref = fingerprint(study)
    verify_wire(rows, part, m)
    job = dict(
        part=part,
        model=m,
        environment=env,
        input_hash=fingerprint(rows),
        software=deployed(),
        spec=models()[m],
        study=ref,
    )
    payload = gzip.compress(encode(dict(job=job, inputs=rows)).encode(), mtime=0, compresslevel=3)
    return job, rows, payload


def blocks(part, m, verified=True):
    root = folder(part, m)
    req = json_read(root / "job.json")
    note = json_read(root / "complete.json")
    if verified:
        proof = json_read(root / "verified.json")
        must(
            proof["receipt"] == digest(root / "complete.json") and proof["job"] == fingerprint(req),
            "unchecked input",
        )
    must(note["complete"] and req["software"] == deployed(), "changed code or partial")
    for i, h in enumerate(note["blocks"]):
        data = (root / f"block-{i:03}.json.gz").read_bytes()
        must(sha(data) == h, "block corruption")
        p = json.loads(gzip.decompress(data))
        must(
            fingerprint(p["body"]) == p["hash"]
            and p["body"]["job"] == fingerprint(req)
            and p["body"]["index"] == i,
            "wrong job",
        )
        yield p["body"]


def verify_completed(part, m, prepared=None):
    root = folder(part, m)
    job, rows, _ = prepared or prepare(part, m)
    must(json_read(root / "job.json") == job, "changed request")
    note = json_read(root / "complete.json")
    counts = Counter()
    must(
        note["complete"] and len(note["blocks"]) == len(list(root.glob("block-*.json.gz"))),
        "incomplete",
    )
    must(
        job["environment"] == fingerprint(note["env"]) or part == "technical",
        "unauthorized environment",
    )
    tok = tokenizer(m)
    for i, (chunk, data) in enumerate(zip(batches(rows), blocks(part, m, False), strict=True)):
        must(fingerprint(chunk) == data["inputs"], "changed input")
        counts.update(audit(chunk, m, part, tok, data["entries"], data["waves"]))
        if i == 0:
            from slot_wire import same_tokens

            audit(chunk, m, part, tok, data["repeat"], data["repeat_waves"])
            must(same_tokens(data["repeat"]) == same_tokens(data["entries"]), "repeat drift")
            for a, b in zip(data["entries"], data["repeat"], strict=True):
                for key in a["order"]:
                    for j, k in zip(
                        a["calls"][key]["attempts"], b["calls"][key]["attempts"], strict=True
                    ):
                        if j["sample"]:
                            must(
                                max(abs(x - y) for x, y in zip(j["logp"], k["logp"], strict=True))
                                <= 0.001,
                                "repeat logp drift",
                            )
        else:
            must(not data["repeat"] and not data["repeat_waves"], "extra repeats")
    proof = dict(
        job=fingerprint(job),
        receipt=digest(root / "complete.json"),
        inputs=job["input_hash"],
        event_count=dict(counts),
        items=len(rows),
    )
    put(root / "verified.json", proof)
    print("Verified", part, m, len(rows), dict(counts), flush=True)
    return proof


def accept(part, m, job, rows, note, blobs):
    root = folder(part, m)
    must(len(note["blocks"]) == len(blobs) <= len(list(batches(rows))), "block count")
    for i, (chunk, blob, dig) in enumerate(
        zip(list(batches(rows))[: len(blobs)], blobs, note["blocks"], strict=True)
    ):
        must(sha(blob) == dig, "transfer error")
        checked_block(blob, fingerprint(job), i, chunk)
        save_once(root / f"block-{i:03}.json.gz", blob)
    if note["complete"]:
        must(len(blobs) == len(list(batches(rows))), "complete but missing block")
        put(root / "complete.json", note)


def stored(part, m, job, rows, verify_all=False):
    """Recover existing durable receipts after an interrupted client, with no new inference."""
    transfer = remote_receipt(job)
    if transfer is None:
        return False
    note, blobs = transfer
    if verify_all:
        must(note == json_read(folder(part, m) / "complete.json"), "changed return receipt")
    accept(part, m, job, rows, note, blobs)
    put(
        folder(part, m) / "reread.json",
        dict(
            job=fingerprint(job),
            files=len(blobs),
            bytes=sum(map(len, blobs)),
            verified=digest(folder(part, m) / "complete.json"),
        ),
    )
    return True


def attempt(part, m, limit, cloud, packet):
    job, rows, payload = packet
    root = folder(part, m)
    if part != "technical":
        from commitment import verify

        must(cloud.image.object_id == verify()["image"], "image drift")
    with ledger.reserve(
        "L40S",
        part + "-" + m + "-" + fingerprint(job)[:12],
        limit + 265,
        cloud.app.app_id,
        model=m,
        part=part,
    ) as (r, meta):
        meta.update(image=cloud.image.object_id)
        put(
            root / ("launch-" + r["id"] + ".json"),
            dict(started=now(), app=cloud.app.app_id, **meta),
        )
        t = time.monotonic()
        note = cloud.infer.with_options(timeout=limit).remote(sha(payload), r["cutoff"] - 245)
        meta.update(worker=note["elapsed_s"], complete=note["complete"])
        put(
            root / ("response-" + r["id"] + ".json"), dict(note=note, client_s=time.monotonic() - t)
        )
    # No GPU resource remains during host transfer.
    if note["complete"]:
        must(stored(part, m, job, rows), "durable receipt not found")
        must(note == json_read(root / "complete.json"), "changed return receipt")
    return note["complete"]


def run(part, names, limit, mode="run"):
    import expand_jobs as cloud

    todo = {}
    for m in names:
        root = folder(part, m)
        job, rows, payload = prepare(part, m)
        if mode == "run":
            put(root / "job.json", job)
        else:
            must(json_read(root / "job.json") == job, "old packet changed")
        if mode == "remote" or (
            mode == "run"
            and not (root / "complete.json").exists()
            and any(root.glob("launch-*.json"))
        ):
            present = stored(part, m, job, rows, mode == "remote")
            must(mode != "remote" or present, "Remote result missing")
        if mode != "run" or (root / "complete.json").exists():
            verify_completed(part, m, (job, rows, payload))
        else:
            todo[m] = job, rows, payload
    if not todo:
        return
    if part == "technical":
        windows = {m: limit or 600 for m in todo}
    else:
        from commitment import windows_for

        windows = windows_for(part, todo, limit)
    must(all(300 <= n <= 9100 for n in windows.values()) and len(todo) <= 4, "concurrent limit")
    must(
        ledger.snapshot()
        + ledger.price("build", 1800)
        + sum(ledger.price("L40S", n + 265) for n in windows.values())
        < ledger.LIMIT,
        "over-reserved",
    )
    for _, _, payload in todo.values():
        must(send(payload) == sha(payload), "staging failure")
    with ledger.application(
        cloud.app, "gpu-" + part + "-" + "-".join(todo) + "-" + implementation()[:10]
    ):
        with ThreadPoolExecutor(max_workers=len(todo)) as ex:
            f = {m: ex.submit(attempt, part, m, windows[m], cloud, pkt) for m, pkt in todo.items()}
            for m, res in f.items():
                print(m, "complete", res.result(), flush=True)
    ledger.snapshot()
    for m, pkt in todo.items():
        if (folder(part, m) / "complete.json").exists():
            verify_completed(part, m, pkt)
    must(
        all((folder(part, m) / "verified.json").exists() for m in todo), "Partial, resume required"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("technical", "probe", "evaluation"))
    cli.add_argument("models", nargs="+", choices=NAMES)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--mode", choices=("run", "verify", "remote"), default="run")
    args = cli.parse_args()
    run(args.part, args.models, args.limit, args.mode)
