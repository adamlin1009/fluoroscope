"""Transport-only fallback for a failed Modal return after a completed volume commit.

No dispatch, model load, retry, new selection or change to a worker. Run this
after a client failure. Leave the entire unclosed cost reservation in place.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import sys
import json

from modal import Volume

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from study import WORK, must
from common import digest, json_read, sha, put
from collect import folder, job_for, make_inputs, check_local
from wire import batches, fingerprint
from device import save_once, checked_block
from freeze import verify


def get(vol, key):
    return b"".join(vol.read_file(key))


def recover(model, promote):
    cfg = verify()
    phase = "evaluation"
    dst = folder(phase, model)
    job = json_read(dst / "job.json")
    rows = make_inputs(phase, model)
    must(job == job_for(phase, model, rows), "Request drift")
    job_id = fingerprint(job)
    root = f"/evaluation/{job_id}/"
    scratch = WORK / "private" / "transfer" / job_id
    scratch.mkdir(exist_ok=True, parents=True)
    chunks = list(batches(rows))
    starts = list(dst.glob("launch-*.json"))
    must(len(starts) == 1 and json_read(starts[0])["image"] == cfg["image"], "Expected one launch")
    tag = starts[0].stem[7:]
    if not promote:
        v = Volume.from_name("fluoroscope-draft-predictions-v1")
        files = [Path(f.path).name for f in v.iterdir(root)]
        names = [f for f in files if f.startswith("run-") and f.endswith(".json")]
        expected = ["environment.json", *(f"block-{i:03}.json.gz" for i in range(len(chunks)))]
        must(
            len(names) == 1 and sorted(files) == sorted(expected + names),
            "Ambiguous or unfinished job",
        )
        receipt = get(v, root + names[0])
        note = json.loads(receipt)
        env = get(v, root + "environment.json")
        must(
            fingerprint(json.loads(env)) == job["environment"] and json.loads(env) == note["env"],
            "Wrong environment",
        )
        must(
            names[0] == f"run-{fingerprint(note)}.json"
            and note["complete"]
            and len(note["blocks"]) == len(chunks),
            "Wrong receipt",
        )
        save_once(scratch / names[0], receipt)
        save_once(scratch / "environment.json", env)

        def fetch(i):
            path = scratch / f"block-{i:03}.json.gz"
            buf = path.read_bytes() if path.exists() else get(v, root + path.name)
            must(sha(buf) == note["blocks"][i], "Blob integrity")
            checked_block(buf, job_id, i, chunks[i])
            save_once(path, buf)
            return len(buf)

        with ThreadPoolExecutor(max_workers=6) as pool:
            total = sum(pool.map(fetch, range(len(chunks))))
        print(model, "verified", len(chunks), "original blocks,", total, "bytes")
        return
    (path,) = scratch.glob("run-*.json")
    note = json_read(path)
    must(
        path.name == f"run-{fingerprint(note)}.json" and digest(path) == fingerprint(note),
        "Changed volume receipt",
    )
    must(
        note["env"] == json_read(scratch / "environment.json")
        and fingerprint(note["env"]) == job["environment"],
        "Environment mismatch",
    )
    must(note["complete"] and len(note["blocks"]) == len(chunks), "Missing blocks")
    target = dst / f"return-{tag}.json"
    if target.exists():
        must(json_read(target)["receipt"] == note, "Different direct return")
    for i, chunk in enumerate(chunks):
        path_i = scratch / f"block-{i:03}.json.gz"
        buf = path_i.read_bytes()
        must(sha(buf) == note["blocks"][i], "Changed block")
        checked_block(buf, job_id, i, chunk)
        save_once(dst / path_i.name, buf)
    if not target.exists():
        put(
            target,
            dict(
                receipt=note,
                client_s=None,
                transport="volume read after client return failure",
                volume_receipt=digest(path),
            ),
        )
    put(dst / "complete.json", note)
    check_local(phase, model)
    print(model, "verified volume receipt", digest(path))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=["mistral", "gemma"])
    cli.add_argument("--promote", action="store_true")
    opt = cli.parse_args()
    recover(opt.model, opt.promote)
