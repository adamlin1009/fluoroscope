"""Detached CPU coordinator. Each independent block runs in its sealed fit order."""

import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cloud_blocks
import crossover_io as io
import modal

CACHE = "/models"
OUT = "/results"
VOLUME = "fluoroscope-fits-v1"
FIT_LIMIT = 1200
app = modal.App("fluoroscope", include_source=False)
cache = modal.Volume.from_name("fluoroscope-qwen3-v1", create_if_missing=True)
results = modal.Volume.from_name(VOLUME, create_if_missing=True)


def remote_path(source):
    return "/root/" + source.split("/", 1)[1]


image = modal.Image.debian_slim(python_version="3.12")
image = image.env({"HF_HUB_DISABLE_TELEMETRY": "1", "MPLBACKEND": "Agg"})
if modal.is_local():
    image = image.uv_sync(uv_version="0.13.15", frozen=True, extra_options="--no-dev")
    for source in [
        *io.SOURCE,
        "scripts/crossover_io.py",
        "scripts/modal_runner.py",
        "scripts/cloud_blocks.py",
    ]:
        image = image.add_local_file(source, remote_path(source))


def verify_code(plan):
    for source in io.SOURCE:
        if io.sha(Path(remote_path(source))) != plan["sources"][source]:
            raise ValueError(f"Changed remote source {source}")


@app.function(
    image=image,
    volumes={CACHE: cache},
    cpu=2,
    memory=8192,
    timeout=1200,
    retries=0,
    scaledown_window=5,
)
def hydrate(plan):
    from huggingface_hub import snapshot_download

    verify_code(plan)
    path = snapshot_download(
        repo_id=plan["model"],
        revision=plan["revision"],
        allow_patterns=list(plan["weights"]),
        cache_dir=CACHE,
        max_workers=3,
    )
    io.model_check(Path(path), plan["weights"])
    cache.commit()
    print("Pinned model and tokenizer verified", flush=True)
    return path


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=FIT_LIMIT,
    retries=0,
    max_containers=6,
    single_use_containers=True,
    scaledown_window=5,
    volumes={CACHE: cache.with_mount_options(read_only=True), OUT: results},
    # Use native operators. Transformers otherwise tries to fetch CUDA extensions.
    env={"HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO"},
)
def fit(plan, pin, job, model, payload, deadline):
    verify_code(plan)
    if time.time() + FIT_LIMIT > deadline:
        raise RuntimeError("Insufficient time for another fit")
    root = Path(OUT) / pin
    marker = root / job[0] / "published.json"
    if marker.exists():
        record = io.read(marker)
        previous = root / record["folder"]
        io.verify(previous, plan, pin, job, "cuda")
        if io.sha(previous / io.RECEIPT) != record["digest"]:
            raise ValueError("Changed publication record")
        return record
    with TemporaryDirectory() as tmp:
        inputs = Path(tmp)
        for name, data in payload.items():
            path = inputs / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        # Never overwrite failed attempts. Publish a small pointer last.
        folder = "attempts/" + uuid4().hex
        output = root / folder
        try:
            io.fit(Path(model), inputs, output, plan, pin, job, "cuda")
        finally:
            results.commit()
        record = {"folder": folder, "digest": io.sha(output / io.RECEIPT)}
        marker.parent.mkdir(parents=True, exist_ok=True)
        io.write(marker, record)
        results.commit()
        return record


@app.function(
    image=image, cpu=0.25, memory=1024, timeout=8 * 3600, retries=0, scaledown_window=5
)
def run(plan, pin, payload, deadline):
    """Only the coordinator needs to stay alive between worker calls."""
    jobs = io.jobs(plan)
    width = plan.get("parallel_blocks", 1)
    model = hydrate.remote(plan)

    def execute(job):
        print(f"Starting {job[0]}", flush=True)
        files = {k: payload[k] for k in (job[1], "eval.jsonl")}
        record = fit.remote(plan, pin, job, model, files, deadline)
        print(f"Published {job[0]}", flush=True)
        return record

    try:
        records = cloud_blocks.run_blocks(jobs, width, execute, deadline)
    except TimeoutError as exc:
        # Distinguish an exhausted study budget from a pending SDK status poll.
        raise RuntimeError("Fit or dispatch timed out") from exc
    return {"plan": pin, "records": records}
