"""Study-local paths and deterministic records. All times are UTC."""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "artifacts/reviewer/drafts"
TASKS = ("tabfact", "boolq")
READERS = ("llama", "gemma", "mistral")
MODELS = ("qwen", *READERS)
SEED = 20261226
N = 192
TINY = 24
COHORTS = 4
CAP = 4000


def now():
    return datetime.now(UTC).isoformat()


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(contents):
    return hashlib.sha256(contents.encode() if isinstance(contents, str) else contents).hexdigest()


def rank(*key):
    return sha(encode([SEED, *key]))


def seed(*key):
    return int(rank(*key)[:8], 16)


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_frozen(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != text.encode("utf-8"):
            raise RuntimeError(f"Refusing to change {path}")
        return
    temp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temp.open("x", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def put(path, obj):
    write_frozen(
        path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    )


def lines(path, rows):
    write_frozen(path, "".join(encode(r) + "\n" for r in rows))
