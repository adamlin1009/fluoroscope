"""Build a local result-and-replay kit from an allowlist. Exclude model weights,
source downloads, reference files, future prompts, device caches and secrets.
"""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from common import BASE, HERE, TASKS, digest, json_read
from roster import COHORT, PUBLIC, VERSION


def collect():
    public = []
    private = []
    for p in sorted(HERE.rglob("*")):
        key = p.relative_to(HERE)
        if (
            p.is_file()
            and not any(x.startswith(".") or x == "__pycache__" for x in key.parts)
            and p.suffix
            in {
                ".py",
                ".sh",
                ".toml",
                ".md",
                ".csv",
                ".json",
                ".jsonl",
                ".lock",
                ".sha256",
                ".pdf",
                ".png",
                ".zip",
            }
        ):
            public.append(p)
    for receipt in sorted((HERE / "results").glob("*/outputs.sha256.json")):
        run = BASE / "runs" / receipt.parent.name
        for f, expected in json_read(receipt).items():
            if Path(f).parts[0] not in {"predictions", "repeat"} or ".." in Path(f).parts:
                raise ValueError("Invalid raw path")
            if digest(run / f) != expected:
                raise ValueError("Modified raw output")
            private.append(run / f)
        private.extend(sorted((run / "runtime").glob("*.json")))
    for task in TASKS:
        private.append(BASE / "inputs" / COHORT / f"{task}.jsonl")
    for f in ("label-access.json", "blind-panel.json"):
        private.append(BASE / "runs" / VERSION / f)
    for f, expected in json_read(HERE / "format_trial.json")["raw_sha256"].items():
        p = BASE / "runtime/format-trial" / f
        if digest(p) != expected:
            raise ValueError("Changed synthetic output")
        private.append(p)
    if not all(
        (PUBLIC / f).exists()
        for f in ["manifest.json", "pilot.pdf", "PILOT.md", "independent.json"]
    ):
        raise ValueError("Missing report")
    project = HERE.parents[1]
    files = {}
    for f in (*public, *private):
        key = f.relative_to(project)
        if f.is_symlink() or f.resolve() != f or ".." in key.parts:
            raise ValueError("Unexpected link or file location")
        if f in private and any(
            s in key.parts for s in ["keys", "sources", "future", "models", "venv"]
        ):
            raise ValueError("Unexpected private folder")
        files[key.as_posix()] = f
    return files


def build():
    items = collect()
    root = BASE / "deliverables"
    root.mkdir(exist_ok=True)
    target = root / ("fluoroscope-draft-pilot-private-" + VERSION + ".zip")
    if target.exists():
        raise FileExistsError(target)
    explanation = (
        """Fluoroscope | Private, outcome-blind pilot kit

Open studies/drafts/results/"""
        + VERSION
        + """/PILOT.md or pilot.pdf.
Includes local raw generations with quoted source text. Do not redistribute without
checking source and model terms. No reference labels or future source prompts are
included. The proposed manifests identify inputs by hash.

On the original software platform, unpack and run from this directory
  shasum -a 256 -c SHA256SUMS
  export UV_PROJECT_ENVIRONMENT="$PWD/artifacts/reviewer/drafts/venv"
  uv sync --project studies/drafts --locked --python 3.12
  bash studies/drafts/run.sh replay

No inference is necessary. Exact figure checks use the original rendering environment.
Corpus-wide intake tests require the separate local cache. Do not run setup for replay.
"""
    )
    hashes = []
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:

        def add(key, blob):
            entry = ZipInfo(key)
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = (0o100755 if key.endswith(".sh") else 0o100600) << 16
            z.writestr(entry, blob)
            hashes.append(hashlib.sha256(blob).hexdigest() + "  " + key + "\n")

        add("START.txt", explanation.encode("utf-8"))
        add("artifacts/.gitignore", b"*\n")
        add("studies/drafts/.gitignore", (HERE / ".gitignore").read_bytes())
        for key, f in sorted(items.items()):
            add(key, f.read_bytes())
        add("SHA256SUMS", "".join(hashes).encode("utf-8"))
    target.chmod(0o600)
    with ZipFile(target) as z:
        assert not z.testzip() and len(z.namelist()) == len(set(z.namelist())) == len(items) + 4
    print(len(items) + 4, "files", target.stat().st_size, "bytes", digest(target))


if __name__ == "__main__":
    build()
