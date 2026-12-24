"""Read the existing model and adapter volumes, writing only new scores."""

import json
import time
from hashlib import sha256
from pathlib import Path

import crossover_io as io
import modal
import modal_runner as prior
import wording_worker as worker

app = modal.App("fluoroscope-wording", include_source=False)
scores = modal.Volume.from_name("fluoroscope-wording-v1", create_if_missing=True)
image = prior.image
if modal.is_local():
    for path in worker.WORKER:
        if path not in io.SOURCE and path != "scripts/crossover_io.py":
            image = image.add_local_file(path, prior.remote_path(path))


resources = {
    "image": image,
    "gpu": "L40S",
    "cpu": 4,
    "memory": 32768,
    "retries": 0,
    "max_containers": 1,
    "scaledown_window": 5,
    "volumes": {
        prior.CACHE: prior.cache.with_mount_options(read_only=True),
        prior.OUT: prior.results.with_mount_options(read_only=True),
        "/scores": scores,
    },
    "env": {"HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO"},
}


@app.function(timeout=2100, **resources)
def evaluate(raw, pin, payload, deadline):
    return _score(raw, pin, payload, deadline, 2100)


@app.function(timeout=600, **resources)
def pilot(raw, pin, payload, deadline):
    return _score(raw, pin, payload, deadline, 600)


def _score(raw, pin, payload, deadline, timeout):
    if sha256(raw).hexdigest() != pin or time.time() + timeout > deadline:
        raise ValueError("Invalid plan or expired launch window")
    plan = json.loads(raw)
    if (plan["study"] == "selection-v1") != (timeout == 600):
        raise ValueError("Unexpected worker for this study")
    worker.verify_source(plan)
    model = (
        Path(prior.CACHE)
        / ("models--" + plan["model"].replace("/", "--"))
        / "snapshots"
        / plan["revision"]
    )
    parent = Path(prior.OUT) / plan["parent"]
    out = Path("/scores") / pin
    out.mkdir()
    try:
        meta = worker.run(plan, payload, model, parent, out)
        io.write(out / "summary.json", dict(meta, plan=pin))
        io.write(out / io.RECEIPT, {"plan": pin, "files": io.inventory(out)})
    finally:
        scores.commit()
    return io.sha(out / io.RECEIPT)
