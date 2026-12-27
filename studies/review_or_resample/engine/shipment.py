"""Host-only integrity checks for oversized RPC arguments and air-gapped results."""

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from binding import must, sha
from slot_wire import fingerprint


def send(payload):
    """An isolated worker cannot use a presigned external S3 URL."""
    import modal

    volume = modal.Volume.from_name("fluoroscope-expansion-stimuli-v1", create_if_missing=True)
    h = sha(payload)
    path = "/" + h + ".gz"
    try:
        with volume.batch_upload() as batch:
            batch.put_file(io.BytesIO(payload), path)
    except FileExistsError:
        pass
    must(b"".join(volume.read_file(path)) == payload, "input volume integrity")
    return h


def remote_receipt(job):
    """Require the original worker's content-addressed receipt, even on a restart."""
    import modal

    volume = modal.Volume.from_name("fluoroscope-expansion-output-v1")
    prefix = "/" + job["part"] + "/" + fingerprint(job)
    try:
        filenames = [Path(f.path).name for f in volume.iterdir(prefix)]
    except (FileNotFoundError, modal.exception.NotFoundError):
        return None

    def download(k):
        for attempt in range(3):
            try:
                return b"".join(volume.read_file(prefix + "/" + k))
            except (OSError, TimeoutError, modal.exception.ConnectionError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

    must(not any(k.startswith("repeat-failure") for k in filenames), "failed sentinel")
    receipts = []
    for k in filenames:
        if k.startswith("run-") and k.endswith(".json"):
            r = json.loads(download(k))
            must(k == "run-" + fingerprint(r) + ".json", "receipt hash")
            receipts.append(r)
    completed = [n for n in receipts if n["complete"]]
    if not completed:
        return None
    must(
        len(completed) == 1 and completed[0]["env"] == json.loads(download("environment.json")),
        "ambiguous receipt",
    )
    note = completed[0]
    must(
        all(
            r["env"] == note["env"] and r["blocks"] == note["blocks"][: len(r["blocks"])]
            for r in receipts
        ),
        "Changed environment or block prefix after resume",
    )
    expected = [f"block-{i:03}.json.gz" for i in range(len(note["blocks"]))]
    must(set(expected) == {k for k in filenames if k.startswith("block-")}, "stale remote files")
    with ThreadPoolExecutor(max_workers=5) as ex:
        blobs = list(ex.map(download, expected))
    must([sha(b) for b in blobs] == note["blocks"], "remote transfer corruption")
    return note, blobs
