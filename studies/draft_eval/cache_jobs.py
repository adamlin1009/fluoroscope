"""Modal CPU-only model preparation. Receives only public hashes and tokenizer assets."""

import modal

CACHE_NAME = "fluoroscope-draft-review-bf16-v1"
app = modal.App("fluoroscope-draft-cache", include_source=False, tags={"study": "review-bf16"})
cache = modal.Volume.from_name(CACHE_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface-hub==2.8.0", "hf-xet==1.8.2")
    .env(
        {
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "HF_HUB_DOWNLOAD_TIMEOUT": "150",
            "HF_XET_NUM_CONCURRENT_RANGE_GETS": "4",
        }
    )
)
if modal.is_local():
    image = image.add_local_file(__file__, "/root/cache_jobs.py")


@app.function(
    image=image,
    volumes={"/cache": cache},
    max_containers=2,
    timeout=1200,
    startup_timeout=180,
    cpu=(1, 3),
    memory=(3072, 8192),
    retries=0,
    single_use_containers=True,
    scaledown_window=5,
)
def stage(name, spec, assets, cutoff):
    import hashlib
    import json
    import time
    from pathlib import Path

    from huggingface_hub import snapshot_download

    start = time.time()
    if start + 200 >= cutoff:
        raise TimeoutError("Not enough budget for this start")
    if name not in ("qwen", "llama", "gemma", "mistral") or set(assets) != set(spec["tokenizer"]):
        raise ValueError("Invalid model request")
    root = Path("/cache") / name / spec["revision"]
    path = root / "checkpoint"
    out = root / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    for k, data in assets.items():
        if Path(k).name != k or hashlib.sha256(data).hexdigest() != spec["tokenizer"][k]:
            raise ValueError("Unpinned tokenizer")
        f = out / k
        if not f.exists():
            f.write_bytes(data)
        if f.read_bytes() != data:
            raise RuntimeError("Unexpected tokenizer in volume")
    marker = root / "attestation.json"
    if not marker.exists():
        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            token=False,
            local_dir=path,
            allow_patterns=list(spec["inputs"]),
            max_workers=2,
        )
    bytes_seen = 0
    if any(f.name not in spec["inputs"] for f in path.iterdir() if f.is_file()):
        raise ValueError("Unexpected file in checkpoint")
    for k, v in spec["inputs"].items():
        if time.time() > cutoff:
            raise TimeoutError("Budget window expired")
        if Path(k).name != k:
            raise ValueError("Unexpected file path")
        with (path / k).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != v:
                raise ValueError(f"Invalid upstream blob {k}")
        bytes_seen += (path / k).stat().st_size
    if marker.exists() and json.loads(marker.read_bytes()) != spec:
        raise ValueError("Existing attestation does not match")
    if not marker.exists():
        marker.write_text(json.dumps(spec, sort_keys=True))
    cache.commit()
    return {
        "seconds": time.time() - start,
        "bytes": bytes_seen,
        "revision": spec["revision"],
        "digest": hashlib.sha256(marker.read_bytes()).hexdigest(),
    }
