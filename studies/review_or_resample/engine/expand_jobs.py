"""Minimal Modal app. No repository or implicit source mounts."""

import modal

app = modal.App(
    "fluoroscope-expansion-bf16", include_source=False, tags={"study": "review-expansion"}
)
cache = modal.Volume.from_name("fluoroscope-draft-review-bf16-v1")
outputs = modal.Volume.from_name("fluoroscope-expansion-output-v1", create_if_missing=True)
stimuli = modal.Volume.from_name("fluoroscope-expansion-stimuli-v1")
GPU_TIMEOUT = 9100
STARTUP = 240
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libnuma1", "libgomp1")
    .uv_pip_install(
        "vllm==0.36.0",
        "torch==2.14.0",
        "transformers==5.27.1",
        "tokenizers==0.23.3",
        "jinja2==3.1.6",
        "huggingface-hub==2.8.0",
        "sentencepiece==0.2.3",
    )
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "OMP_NUM_THREADS": "3",
            "OPENBLAS_NUM_THREADS": "2",
            "RAYON_NUM_THREADS": "3",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "VLLM_BATCH_INVARIANT": "1",
            "VLLM_LOGGING_LEVEL": "WARNING",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
)
if modal.is_local():
    from binding import mounts

    for f in mounts():
        mount = "/root/" if f.name == "expand_jobs.py" else "/root/worker/"
        image = image.add_local_file(f, mount + f.name)


@app.function(
    image=image,
    gpu="L40S",
    cpu=(2, 4),
    memory=(24576, 49152),
    timeout=GPU_TIMEOUT,
    startup_timeout=STARTUP,
    retries=0,
    scaledown_window=5,
    max_containers=4,
    single_use_containers=True,
    volumes={
        "/cache": cache.with_mount_options(read_only=True),
        "/stored": outputs,
        "/stimuli": stimuli.with_mount_options(read_only=True),
    },
    block_network=True,
)
def infer(payload_digest, cutoff):
    import hashlib
    import re
    from pathlib import Path
    import sys

    sys.path.insert(0, "/root/worker")
    import exp_device as device

    if not re.fullmatch("[0-9a-f]{64}", payload_digest):
        raise ValueError("Payload path")
    payload = Path("/stimuli", payload_digest + ".gz").read_bytes()
    if hashlib.sha256(payload).hexdigest() != payload_digest:
        raise ValueError("Payload digest")
    notes, _ = device.run(payload, cutoff, outputs.commit)
    return notes
