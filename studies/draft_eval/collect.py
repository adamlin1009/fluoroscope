"""Host-side blind preparation, offline verification and bounded dispatch."""

import argparse
import gzip
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from study import BASE, MODELS, P, SEAL, WORK, deployed_hashes, models, must, sources
from common import TASKS, encode, digest, json_read, now, put, rank, sha
from device import GPU, checked_block, save_once
from roster import readout
from wire import audit, batches, fingerprint, verify_wire
import budget


def implementation():
    return fingerprint(deployed_hashes())


def folder(part, model):
    return WORK / "private" / part / implementation() / model


def ordered(part, model):
    rows = sources(part)
    for i in range(max(map(len, rows.values()))):
        for task in sorted(TASKS, key=lambda t: rank("order", model, i, t)):
            if i < len(rows[task]):
                yield task, i, rows[task][i]


def drafts(row):
    return [row["calls"][f"w{j}"]["delivered"] for j in range(3)]


def make_inputs(part, model):
    """IDs and task text only plus necessary anonymous writer advice. No file uploads."""
    out = []
    if model != "qwen":
        writers = load(part, "qwen")
    for task, i, source in ordered(part, model):
        row = {"id": source["id"], "task": source["task"]}
        if model != "qwen":
            row["drafts"] = drafts(writers[source["id"]])
            if part == "bridge":
                row["saved"] = drafts(readout("qwen", task, i))
        out.append(row)
    verify_wire(out, part, model)
    return out


def job_for(part, model, rows):
    expected = None
    bound = {}
    if part == "evaluation":
        from freeze import verify

        study = verify()
        expected = study["environment"][model]
        bound = {"study": fingerprint(study)}
    return dict(
        **bound,
        model=model,
        part=part,
        environment=expected,
        software=deployed_hashes(),
        input_hash=fingerprint(rows),
        spec=models()[model],
        pilot_seal=SEAL,
        manifest=digest(P / "manifest.json"),
    )


def pack(part, model, rows):
    verify_wire(rows, part, model)
    job = job_for(part, model, rows)
    return job, gzip.compress(
        encode({"job": job, "inputs": rows}).encode(), compresslevel=3, mtime=0
    )


def local_tok(model):
    from transformers import AutoTokenizer

    path = BASE / "models" / model
    for k, v in models()[model]["tokenizer"].items():
        must(digest(path / k) == v, "Wrong local tokenizer")
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def validated(part, model):
    """Check a completed return independently of the remote process."""
    path = folder(part, model)
    rows = make_inputs(part, model)
    job = job_for(part, model, rows)
    must(json_read(path / "job.json") == job, "Request has changed")
    note = json_read(path / "complete.json")
    must(note["complete"] and len(note["blocks"]) == len(list(batches(rows))), "Incomplete job")
    must(GPU in note["env"]["gpu"], "GPU type mismatch")
    if part == "evaluation":
        must(job["environment"] == fingerprint(note["env"]), "Environment")
    tok = local_tok(model)
    n = 0
    for i, (chunk, want) in enumerate(zip(batches(rows), note["blocks"], strict=True)):
        saved = path / f"block-{i:03}.json.gz"
        must(digest(saved) == want, "Corrupt local block")
        data = checked_block(saved.read_bytes(), fingerprint(job), i, chunk)
        n += sum(audit(chunk, model, tok, data["entries"], data["waves"]))
        if i == 0:
            audit(chunk, model, tok, data["repeat"], data["repeat_waves"])
    must(len(list(path.glob("block-*.json.gz"))) == len(note["blocks"]), "Extra blocks")
    return dict(
        items=len(rows),
        attempts=n,
        input_sha256=job["input_hash"],
        job=fingerprint(job),
        run=digest(path / "complete.json"),
        env=fingerprint(note["env"]),
    )


def check_local(part, model):
    path = folder(part, model)
    stats = validated(part, model)
    put(path / "verified.json", stats)
    print(
        "Verified",
        part,
        model,
        stats["items"],
        "groups and",
        stats["attempts"],
        "attempts",
        flush=True,
    )
    return stats


def read_blocks(part, model):
    p = folder(part, model)
    check = json_read(p / "verified.json")
    job = json_read(p / "job.json")
    must(
        check["run"] == digest(p / "complete.json") and check["job"] == fingerprint(job),
        "Broken chain of custody",
    )
    for i, want in enumerate(json_read(p / "complete.json")["blocks"]):
        import json

        raw = (p / f"block-{i:03}.json.gz").read_bytes()
        must(sha(raw) == want, "File changed since verification")
        decoded = json.loads(gzip.decompress(raw))
        data = decoded["body"]
        must(
            fingerprint(data) == decoded["hash"]
            and data["job"] == check["job"]
            and data["index"] == i,
            "Bad block",
        )
        yield data


@lru_cache(maxsize=2)
def load(part, model):
    result = {r["id"]: r for block in read_blocks(part, model) for r in block["entries"]}
    must(len(result) == json_read(folder(part, model) / "verified.json")["items"], "Missing IDs")
    return result


def recovered(part, model):
    """An interruption can occur after durable return but before the completion marker."""
    dst = folder(part, model)
    final = dst / "complete.json"
    if not final.exists():
        notes = [json_read(f)["receipt"] for f in dst.glob("return-*.json")]
        completed = [n for n in notes if n["complete"]]
        if not completed:
            return False
        must(len(completed) == 1, "Multiple completed returns")
        note = completed[0]
        must(
            note["blocks"]
            and all(
                digest(dst / f"block-{i:03}.json.gz") == d for i, d in enumerate(note["blocks"])
            ),
            "Cannot recover incomplete local transfer",
        )
        put(final, note)
    check_local(part, model)
    return True


def dispatch(part, model, limit, app, fn, image_id):
    rows = make_inputs(part, model)
    job, data = pack(part, model, rows)
    dst = folder(part, model)
    put(dst / "job.json", job)
    if recovered(part, model):
        return
    must(
        json_read(WORK / "private/cache" / (model + ".json"))["revision"]
        == job["spec"]["revision"],
        "Model not ready",
    )
    if part == "evaluation":
        from freeze import verify

        must(verify()["image"] == image_id, "Image changed")
    start = time.monotonic()
    name = part + "-" + model + "-" + fingerprint(job)[:12]
    with budget.provision(GPU, name, limit + 260) as (r, meta):
        meta.update(app=app, model=model, image=image_id, phase=part)
        put(dst / ("launch-" + r["id"] + ".json"), dict(started=now(), **meta))
        print(
            "Start",
            part,
            model,
            len(rows),
            "cases, at most",
            round(r["max_usd"], 2),
            "USD",
            flush=True,
        )
        note, blobs = fn.with_options(timeout=limit).remote(data, r["cutoff"] - 20)
        meta.update(seconds=note["elapsed_s"], complete=note["complete"], blocks=len(blobs))
        if note["complete"]:
            must(len(blobs) == len(list(batches(rows))), "Missing remote batches")
        for i, (blob, d) in enumerate(zip(blobs, note["blocks"], strict=True)):
            must(sha(blob) == d, "Transfer failure")
            save_once(dst / f"block-{i:03}.json.gz", blob)
        put(
            dst / ("return-" + r["id"] + ".json"),
            dict(receipt=note, client_s=time.monotonic() - start),
        )
        if note["complete"]:
            put(dst / "complete.json", note)
    must(note["complete"], "Incomplete. Resume the same job under a new reservation.")
    check_local(part, model)


def launch(part, names, limit):
    import platform_jobs as gpu
    from hydrate import charged_app

    must(
        bool(names) and len(set(names)) == len(names) and all(n in MODELS for n in names), "Roster"
    )
    must(len(names) == 1 or "qwen" not in names, "Collect and verify the writer first")
    must(180 <= limit <= gpu.GPU_TIMEOUT, "Required timeout")
    if part == "evaluation":
        from freeze import verify

        verify()
    else:
        must(part == "bridge", "Invalid part")
    todo = []
    for name in names:
        if not recovered(part, name):
            todo.append(name)
    if not todo:
        return
    if "qwen" not in todo:
        check_local(part, "qwen")
        load(part, "qwen")
    must(
        budget.total() + len(todo) * budget.quote(GPU, limit + 260) + budget.quote("build", 2400)
        < budget.CEILING,
        "Not enough budget for the requested parallelism",
    )
    key = "gpu-" + part + "-" + "-".join(todo) + "-" + implementation()[:12]
    with charged_app(gpu.app, key) as live:
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [
                pool.submit(dispatch, part, m, limit, live.app_id, gpu.infer, gpu.image.object_id)
                for m in todo
            ]
            for task in tasks:
                task.result()
    budget.report()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", choices=["bridge", "evaluation"])
    cli.add_argument("names", nargs="+", choices=MODELS)
    cli.add_argument("--limit", type=int, default=600)
    args = cli.parse_args()
    launch(args.part, args.names, args.limit)
