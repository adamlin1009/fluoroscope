"""Transport-only replay recovery. Does not create a cloud app or access any labels."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from replay_local import DEST, PAYLOAD, WORKER, prepare, save, sha, must, encode


def restore():
    vol = modal.Volume.from_name("fluoroscope-expansion-output-v1")
    prefix = f"/whitebox/{PAYLOAD}/"
    names = {Path(f.path).name for f in vol.iterdir(prefix)}

    def read(k):
        return b"".join(vol.read_file(prefix + k))

    notes = [json.loads(read(k)) for k in names if k.startswith("run-") and k.endswith(".json")]
    (note,) = [x for x in notes if x["complete"]]
    must("run-" + sha(encode(note)) + ".json" in names, "Receipt name")
    must(note["job"] == PAYLOAD and note["worker"] == WORKER, "Worker identity")
    for part in ("environment", "fixture"):
        must(
            json.loads(read(part + ".json")) == note[{"environment": "env"}.get(part, part)],
            "Attestation",
        )
    names_expected = {f"block-{i:03}.npz" for i in range(len(note["blocks"]))}
    must({k for k in names if k.startswith("block-")} == names_expected, "Missing or excess blocks")

    def download(i):
        f = f"block-{i:03}.npz"
        p = DEST / f
        b = p.read_bytes() if p.exists() else read(f)
        must(sha(b) == note["blocks"][i], "Digest")
        save(p, b)

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(download, range(len(note["blocks"]))))
    save(DEST / "complete.json", encode(note))
    print(prepare.verify(DEST))


if __name__ == "__main__":
    restore()
