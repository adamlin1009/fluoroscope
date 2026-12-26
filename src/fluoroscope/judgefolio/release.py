"""Prepare only the requested part of the public release, with Git object checks."""

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STUDY = Path("docs/research/judgefolio")
ROOT = Path("artifacts/reviewer/judgefolio")
REVISION = "fdb7ff612f6277b8deb1debf3f6813df268a8d99"
UPSTREAM = f"https://raw.githubusercontent.com/Chao1208/judgefolio/{REVISION}"


def entries(split):
    manifest = json.loads((STUDY / "release.json").read_text())
    if split not in ("train", "test") or manifest["commit"] != REVISION:
        raise ValueError("Unknown part or release")
    files = {}
    for name, oid in manifest["blobs"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(name)
        if name.startswith("data/votes/"):
            if name.startswith("data/votes/test/") and split == "train":
                continue
            if not name.startswith(("data/votes/test/", "data/votes/train/")):
                raise ValueError(name)
        elif not (
            name.startswith("code/judgefolio/")
            and name.endswith(".py")
            or name in ("data/tasks.csv", "code/protocol.json")
        ):
            raise ValueError(name)
        files[name] = oid
    return files


def check(data: bytes, oid: str):
    # Published Git blob ID, including the Git object header.
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
        raise ValueError(f"Unexpected content for release blob {oid}")


def prepare(split, root=ROOT, fetch=False):
    files = entries(split)

    def obtain(pair):
        name, oid = pair
        dst = root / name
        if dst.is_file() or not fetch:
            check(dst.read_bytes(), oid)
            return
        for delay in (0, 1, 3, 8):
            time.sleep(delay)
            try:
                with urllib.request.urlopen(f"{UPSTREAM}/{name}", timeout=45) as resp:
                    data = resp.read()
                break
            except OSError:
                if delay == 8:
                    raise
        check(data, oid)
        dst.parent.mkdir(exist_ok=True, parents=True)
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dst)

    with ThreadPoolExecutor(6) as executor:
        list(executor.map(obtain, files.items()))
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "part", choices=("train", "test"), help="test also requires training histories"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--fetch", action="store_true", help="download missing files")
    args = parser.parse_args()
    print(
        f"{args.part} verified {prepare(args.part, args.root, args.fetch)} blobs from {REVISION}"
    )
