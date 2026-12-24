"""One bounded layout job. Only new outputs persist beyond the worker."""

import time
from pathlib import Path
from tempfile import TemporaryDirectory

import crossover_io as io
import layout_worker as worker
import modal
import modal_runner as prior

TIMEOUT = 960
app = modal.App("fluoroscope-layout", include_source=False)
scores = modal.Volume.from_name("fluoroscope-wording-v1", create_if_missing=False)
image = prior.image
if modal.is_local():
    for source in worker.WORKER:
        if source not in io.SOURCE and source not in (
            "scripts/crossover_io.py",
            "scripts/modal_runner.py",
            "scripts/cloud_blocks.py",
        ):
            image = image.add_local_file(source, prior.remote_path(source))


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=TIMEOUT,
    retries=0,
    max_containers=1,
    scaledown_window=5,
    volumes={
        prior.CACHE: prior.cache.with_mount_options(read_only=True),
        "/scores": scores,
    },
    env={
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_HUB_DOWNLOAD_TIMEOUT": "90",
        "USE_HUB_KERNELS": "NO",
    },
)
def evaluate(raw, pin, requests, deadline):
    if time.time() + TIMEOUT > deadline:
        raise ValueError("Expired layout launch window")
    plan, examples = worker.checked(raw, pin, requests)
    for source in worker.WORKER:
        if io.sha(Path(prior.remote_path(source))) != plan["sources"][source]:
            raise ValueError("Unpinned remote source")
    out = Path("/scores") / pin
    out.mkdir()
    try:
        with TemporaryDirectory() as tmp:
            info = worker.run(plan, examples, prior.CACHE, tmp, out)
        info["plan"] = pin
        io.write(out / "summary.json", info)
        io.write(out / io.RECEIPT, {"plan": pin, "files": io.inventory(out)})
    finally:
        scores.commit()
    return io.sha(out / io.RECEIPT)
