"""Minimal Modal app. No repository or implicit source mounts."""

import modal

app = modal.App("fluoroscope-review-bf16", include_source=False, tags={"study": "review-bf16"})
cache = modal.Volume.from_name("fluoroscope-draft-review-bf16-v1")
outputs = modal.Volume.from_name("fluoroscope-draft-predictions-v1", create_if_missing=True)
GPU_TIMEOUT = 3600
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
    from study import deployment_code

    for f in deployment_code():
        mount = "/root/" if f.name == "platform_jobs.py" else "/root/worker/"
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
    max_containers=3,
    single_use_containers=True,
    volumes={"/cache": cache.with_mount_options(read_only=True), "/stored": outputs},
    block_network=True,
)
def infer(payload, cutoff):
    import sys

    sys.path.insert(0, "/root/worker")
    import device

    return device.run(payload, cutoff, outputs.commit)
