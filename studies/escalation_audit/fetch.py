"""Fetch only pinned, public prediction banks. No model, API key or paid workload."""

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "artifacts/reviewer/bridge_audit"
SOURCE = CACHE / "source"
REVISION = "2b8fbcfb1a8262c1acccb10fa1f2d4707a2d2296"
BLOBS = {
    "strategyqa": "e56809a7c4ff6ddd1065b0fd63ad15052e9ccde6",
    "mmlu": "74c69df2c4e3fdc8f282f78613a4f0cda2a13ca6",
    "gsm8k": "b7e460b15d207daf525161be0b5f24ab346598fb",
    "svamp": "4e6000e8bcee10d40b7642b16c954fee4b00302c",
    "gqa": "0045a84af5992fa121b0185d033ae905f5ea859c",
    "jigsaw": "78f68d1c0afdb31263715204e5f8d0ade5d2012d",
}


def verify(path: Path, task: str):
    data = path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != BLOBS[task]:
        raise ValueError(f"unexpected Git object for {task}")
    return hashlib.sha256(data).hexdigest()


def fetch(task, directory=SOURCE, *, offline=True):
    if task not in BLOBS:
        raise ValueError("not a specified bank")
    name = task + "_predictions.csv"
    dest = directory / name
    if not dest.exists():
        if offline:
            raise FileNotFoundError(f"{name} missing. See reproduction instructions.")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/google-deepmind/proeval/{REVISION}/data/{name}"
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
            tmp = Path(f.name)
        try:
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--retry",
                    "3",
                    "--max-time",
                    "150",
                    "-o",
                    str(tmp),
                    url,
                ],
                check=True,
            )
            verify(tmp, task)
            os.link(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    verify(dest, task)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--public-download",
        action="store_true",
        help="permit downloads from pinned GitHub revision",
    )
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    for task in list(BLOBS)[:2] if args.dev_only else BLOBS:
        path = fetch(task, offline=not args.public_download)
        print(task, verify(path, task), flush=True)
