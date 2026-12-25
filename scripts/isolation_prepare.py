"""Prepare exact requests and inputs for the exploratory decomposition."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import centered_worker as worker
import crossover_io as io
from centered_prepare import DOC, MODELS
from huggingface_hub import snapshot_download
from isolation_inputs import requests

from fluoroscope.reviewer.data import jsonl
from fluoroscope.reviewer.model import tokenizer_for

SOURCES = [
    *worker.WORKER,
    "scripts/isolation_prepare.py",
    "scripts/centered_prepare.py",
    str(MODELS),
    str(DOC / "cases.json"),
    "docs/research/isolation/plan.md",
    "uv.lock",
    "pyproject.toml",
]


def main(folder):
    plan = {"study": "isolation-v1", "models": io.read(MODELS)}
    cases = io.read(DOC / "cases.json")
    rows = requests(cases)
    if (
        len(cases) != 29
        or io.sha(DOC / "cases.json")
        != io.read(DOC / "observations/plan.json")["inputs"]["cases.json"]
    ):
        raise ValueError("Cases changed")
    plan.update(papers=len(cases), open_requests=len(rows))
    with TemporaryDirectory(dir=folder.parent) as t:
        dest = Path(t) / folder.name
        inputs = dest / "inputs"
        inputs.mkdir(parents=True)
        shutil.copyfile(DOC / "cases.json", inputs / "cases.json")
        (inputs / "requests.jsonl").write_bytes(jsonl(rows))
        for key, spec in plan["models"].items():
            path = snapshot_download(
                spec["repo"],
                revision=spec["revision"],
                allow_patterns=list(spec["weights"]),
                local_files_only=True,
            )
            tokenizer = tokenizer_for({"model": path, "revision": None})
            tokens, metadata = worker.tokenize(plan, tokenizer, rows, key)
            (inputs / f"{key}.ids.jsonl").write_bytes(
                jsonl([tokens.answers, *tokens.prompts])
            )
            (inputs / f"{key}.positions.jsonl").write_bytes(jsonl(metadata))
            print(key, len(rows), tokens.digest, flush=True)
        for source in SOURCES:
            sub = dest / "source" / source
            sub.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, sub)
        plan.update(inputs=io.inventory(inputs), sources=io.inventory(dest / "source"))
        io.write(dest / "plan.json", plan)
        if folder.exists():
            raise FileExistsError(folder)
        dest.rename(folder)
        print(io.sha(folder / "plan.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
