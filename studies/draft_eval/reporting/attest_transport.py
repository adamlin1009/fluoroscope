"""Read-only verification that every local worker response matches its committed Volume copy.

Run on the private host after the ordinary blind check. No new generation.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

from modal import Volume

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from study import MODELS, must
from collect import folder
from common import digest, json_read, put, sha
from wire import fingerprint


def attest(vol, role, check):
    dst = folder("evaluation", role)
    job = fingerprint(json_read(dst / "job.json"))
    root = f"/evaluation/{job}/"
    local = json_read(dst / "complete.json")
    (returned,) = dst.glob("return-*.json")
    response = json_read(returned)
    must(response["receipt"] == local and local["complete"], "No complete response")
    (history,) = check["charges"][role]["history"]
    must(history["response"] == digest(returned) and history["complete"], "Unverified transfer")
    must(check["charges"][role]["complete"] == digest(dst / "complete.json"), "Marker changed")
    marker = f"run-{fingerprint(local)}.json"
    blocks = {f"block-{i:03}.json.gz": h for i, h in enumerate(local["blocks"])}
    names = [Path(f.path).name for f in vol.iterdir(root)]
    must(sorted(names) == sorted([*blocks, marker, "environment.json"]), "Ambiguous volume state")
    receipt = b"".join(vol.read_file(root + marker))
    must(sha(receipt) == fingerprint(local) and json.loads(receipt) == local, "Receipt mismatch")
    env = b"".join(vol.read_file(root + "environment.json"))
    must(
        json.loads(env) == local["env"]
        and fingerprint(local["env"]) == check["roles"][role]["env"],
        "Runtime mismatch",
    )
    if "transport" in response:
        must(response["volume_receipt"] == sha(receipt), "Recovered different worker")

    def size(name):
        blob = b"".join(vol.read_file(root + name))
        must(sha(blob) == blocks[name] and blob == (dst / name).read_bytes(), "Block mismatch")
        return len(blob)

    with ThreadPoolExecutor(max_workers=6) as pool:
        total = sum(pool.map(size, blocks))
    return dict(
        finished=local["finished"],
        receipt=sha(receipt),
        response=digest(returned),
        blocks=len(blocks),
        bytes=total,
        transfer=response.get("transport", "direct"),
        worker_s=local["elapsed_s"],
    )


if __name__ == "__main__":
    target = HERE / "predictions"
    check = json_read(target / "checks.json")
    vol = Volume.from_name("fluoroscope-draft-predictions-v1")
    evidence = {}
    for model in MODELS:
        evidence[model] = attest(vol, model, check)
        print(model, evidence[model]["blocks"], "blocks identical")
    put(target / "transport.json", dict(checks=digest(target / "checks.json"), roles=evidence))
