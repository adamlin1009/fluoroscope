"""Replay the unmodified proposal tests without placing tasks or keys in Git."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path


def test_supplied(tmp_path):
    source = Path(__file__).resolve().parents[1] / "reference"
    for line in (source / "SHA256SUMS").read_text().splitlines():
        want, name = line.split()
        if name.endswith((".csv", ".jsonl")):
            continue
        f = source / name
        assert hashlib.sha256(f.read_bytes()).hexdigest() == want
        shutil.copy(f, tmp_path / name)
    data = tmp_path / "generated"
    for job in (["stint_tables.py", str(data)], ["test_six.py"], ["test_changes.py"]):
        subprocess.run([sys.executable, *job], cwd=tmp_path, check=True)
        if job[0] == "stint_tables.py":
            assert (data / "manifest.json").read_bytes() == (
                tmp_path / "manifest.json"
            ).read_bytes()
            shutil.copy(data / "tasks.jsonl", tmp_path / "tasks.jsonl")
