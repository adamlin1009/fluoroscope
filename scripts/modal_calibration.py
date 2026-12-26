"""Disjoint worker outputs. No incoming inference data or writable weight mounts."""

import time
from pathlib import Path
from tempfile import TemporaryDirectory

import calibration_worker as run
import crossover_io as io
import modal
import modal_runner as prior
import modal_wording as old
import wording_worker as worker

app = modal.App("fluoroscope-calibration", include_source=False)
image = old.image
if modal.is_local():
    for file in run.EXTRA:
        image = image.add_local_file(file, prior.remote_path(file))

COMMON = {
    "image": image,
    "gpu": "L40S",
    "cpu": 4,
    "memory": 32768,
    "retries": 0,
    "scaledown_window": 5,
}


def execute(raw, pin, job, deadline, timeout):
    if time.time() + timeout > deadline:
        raise TimeoutError("Expired scoring window")
    plan = run.check(raw, pin)
    worker.verify_source(plan)
    for file in run.EXTRA:
        if io.sha(Path(prior.remote_path(file))) != plan["sources"][file]:
            raise ValueError("Changed scoring code")
    out = Path("/scores") / pin / job
    out.mkdir(parents=True)
    try:
        if job == "gemma":
            with TemporaryDirectory() as tmp:
                meta = run.gemma(plan, tmp, out)
        else:
            meta = run.qwen(plan, job, prior.CACHE, prior.OUT, out)
        io.write(out / "summary.json", dict(meta, plan=pin, job=job))
        io.write(
            out / io.RECEIPT, {"plan": pin, "job": job, "files": io.inventory(out)}
        )
        return io.sha(out / io.RECEIPT)
    finally:
        old.scores.commit()


@app.function(
    **COMMON,
    timeout=run.Q_TIMEOUT,
    max_containers=5,
    volumes={
        prior.CACHE: prior.cache.with_mount_options(read_only=True),
        prior.OUT: prior.results.with_mount_options(read_only=True),
        "/scores": old.scores,
    },
    env={"HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO"},
)
def qwen(raw, pin, job, deadline):
    if job not in run.JOBS[:-1]:
        raise ValueError("Invalid partition")
    return execute(raw, pin, job, deadline, run.Q_TIMEOUT)


@app.function(
    **COMMON,
    timeout=run.G_TIMEOUT,
    max_containers=1,
    volumes={"/scores": old.scores},
    env={
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_HUB_DOWNLOAD_TIMEOUT": "90",
        "USE_HUB_KERNELS": "NO",
    },
)
def gemma(raw, pin, deadline):
    return execute(raw, pin, "gemma", deadline, run.G_TIMEOUT)
