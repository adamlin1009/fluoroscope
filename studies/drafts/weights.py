"""Stage the pinned snapshots once. Never pass task content to the Hub."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "artifacts/reviewer/drafts"
ROSTER = json.loads((HERE / "models.json").read_text())
FILES = [
    "config.json",
    "generation_config.json",
    "model-*.safetensors",
    "model.safetensors.index.json",
    "tokenizer*",
    "special_tokens_map.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
    "added_tokens.json",
]


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(name, fetch=False):
    repo, rev = ROSTER[name]
    hf = Path(
        snapshot_download(
            repo,
            revision=rev,
            local_files_only=not fetch,
            token=False,
            max_workers=2,
            allow_patterns=FILES,
        )
    )
    names = set(
        json.loads((hf / "model.safetensors.index.json").read_text())["weight_map"].values()
    )
    assert hf.name == rev and all((hf / k).is_file() for k in names)
    inputs = {}
    for f in sorted(hf.iterdir()):
        if f.is_file() and (f.suffix != ".safetensors" or f.name in names):
            inputs[f.name] = digest(f)
            expected = json.loads((HERE / "upstream.json").read_text())[name][f.name]
            actual = (
                inputs[f.name]
                if len(expected) == 64
                else hashlib.sha1(
                    b"blob " + str(f.stat().st_size).encode() + b"\0" + f.read_bytes()
                ).hexdigest()
            )
            if actual != expected:
                raise ValueError(f"Base file differs from the pinned release: {f.name}")
    root = BASE / "models"
    root.mkdir(exist_ok=True, parents=True)
    target = root / name
    if not target.is_dir():
        t = time.perf_counter()
        print(name, "begin", flush=True)
        tmp = root / (name + ".building")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mlx_lm",
                "convert",
                "--hf-path",
                str(hf),
                "--mlx-path",
                str(tmp),
                "-q",
                "--q-bits",
                "8",
                "--q-group-size",
                "64",
                "--q-mode",
                "affine",
                "--dtype",
                "bfloat16",
            ],
            env=dict(os.environ, HF_HUB_OFFLINE="1"),
            check=True,
        )
        tmp.rename(target)
        print(name, "converted in", round(time.perf_counter() - t, 2), "s", flush=True)
    files = {
        f.name: digest(f) for f in sorted(target.iterdir()) if f.is_file() and f.suffix != ".md"
    }
    assert any(n.endswith(".safetensors") for n in files)
    spec = {"base": repo, "revision": rev, "inputs": inputs, "mlx_files": files}
    r = HERE / "checksums"
    r.mkdir(exist_ok=True)
    manifest = r / (name + ".json")
    if manifest.is_file():
        if json.loads(manifest.read_text()) != spec:
            raise ValueError("Model inventory changed for " + name)
    else:
        with manifest.open("x") as file:
            json.dump(spec, file, indent=2, sort_keys=True)
            file.write("\n")
    print(name, "verified", len(inputs), len(files), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*")
    p.add_argument("--fetch", action="store_true")
    opts = p.parse_args()
    for name in opts.names or ROSTER:
        stage(name, opts.fetch)
