"""Freeze the centered study materials before invoking either client."""

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import crossover_io as io
from centered_inputs import open_rows, requests, token_audit

DOC = Path("docs/research/centered")
MODELS = Path("docs/research/layout/models.json")
SOURCES = [
    *io.SOURCE,
    "scripts/crossover_io.py",
    "scripts/modal_runner.py",
    "scripts/cloud_blocks.py",
    "scripts/selection_inputs.py",
    "scripts/evidence_inputs.py",
    "scripts/wording_inputs.py",
    "scripts/layout_inputs.py",
    "scripts/layout_worker.py",
    "scripts/centered_inputs.py",
    "scripts/centered_prepare.py",
    "scripts/centered_hosted.py",
    "scripts/centered_draw.py",
    "scripts/source_audit.py",
    "scripts/arxiv_table_inventory.py",
    str(DOC / "plan.md"),
    str(DOC / "selection.csv"),
    str(DOC / "cases.json"),
    str(MODELS),
    "uv.lock",
    "pyproject.toml",
]


def verify_sources(cases, train):
    import csv

    from centered_draw import draw

    data = draw(train)
    with (DOC / "selection.csv").open() as s:
        picks = list(csv.DictReader(s))
    for paper, screen in zip(data, picks, strict=True):
        if (
            str(paper["index"]),
            "arXiv:" + paper["paper"],
            " ".join(paper["tables"]),
        ) != (screen["index"], screen["paper"], screen["tables"]):
            raise ValueError("Changed draw")
    if [int(r["index"]) for r in picks if r["status"] == "candidate"] != [
        r["index"] for r in cases
    ]:
        raise ValueError("Changed selection")
    for r in cases:
        paper = data[r["index"] - 1]
        if paper["paper"] != r["paper"] or r["paper"] not in r["source"]:
            raise ValueError("Source mismatch")
        t = paper["tables"][str(r["table"])]
        if r["values"] != [
            [t[i][j].removesuffix(r"\%") for j in r["cols"]] for i in r["rows"]
        ]:
            raise ValueError("Source values differ")


def prepare(folder, train):
    from huggingface_hub import snapshot_download

    from fluoroscope.reviewer.data import jsonl
    from fluoroscope.reviewer.model import tokenizer_for

    cases = io.read(DOC / "cases.json")
    verify_sources(cases, train)
    models = io.read(MODELS)
    full = requests(cases)
    rows = open_rows(full)
    with TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)
        inputs = temp / "inputs"
        inputs.mkdir()
        shutil.copyfile(DOC / "cases.json", inputs / "cases.json")
        (inputs / "requests.jsonl").write_bytes(jsonl(full))
        for key, spec in models.items():
            path = snapshot_download(
                spec["repo"],
                revision=spec["revision"],
                allow_patterns=list(spec["weights"]),
                local_files_only=True,
            )
            tokens, spans = token_audit(
                tokenizer_for({"model": path, "revision": None}), rows, key
            )
            (inputs / f"{key}.ids.jsonl").write_bytes(
                jsonl([tokens.answers, *tokens.prompts])
            )
            (inputs / f"{key}.positions.jsonl").write_bytes(jsonl(spans))
            print(key, len(rows), tokens.digest, flush=True)
        for source in SOURCES:
            dst = temp / "source" / source
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, dst)
        io.write(
            temp / "plan.json",
            {
                "study": "centered-v1",
                "models": models,
                "cli": subprocess.check_output(
                    ["codex", "--version"], text=True
                ).strip(),
                "inputs": io.inventory(inputs),
                "sources": io.inventory(temp / "source"),
                "papers": len(cases),
                "open_requests": len(rows),
                "hosted_requests": 16 * len(cases),
            },
        )
        for name in ("inputs", "source", "plan.json"):
            if (folder / name).exists():
                raise FileExistsError(name)
        for name in ("inputs", "source", "plan.json"):
            (temp / name).rename(folder / name)
    print(io.sha(folder / "plan.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("train", type=Path)
    args = cli.parse_args()
    prepare(args.folder, args.train)
