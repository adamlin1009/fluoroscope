"""Rebuild token positions and verify recorded generation text using cached tokenizers."""

import argparse
from hashlib import sha256
from pathlib import Path

import centered_worker as worker
import crossover_io as io
from centered_analysis import DOC, PIN, read_rows
from centered_inputs import open_rows
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from fluoroscope.reviewer.data import jsonl


def verify(folder):
    plan = io.read(folder / "plan.json")
    pin = PIN
    if plan["study"] == "isolation-v1":
        from isolation_analysis import PIN as pin
    if (
        io.sha(folder / "plan.json") != pin
        or io.sha(DOC / "cases.json") != plan["inputs"]["cases.json"]
    ):
        raise ValueError("Wrong plan or cases")
    rows = open_rows(worker.panel(plan, (DOC / "cases.json").read_bytes()))
    expected = {r["request_id"] for r in rows if r["procedure"] == "copy"}
    for model, spec in plan["models"].items():
        files = {
            name: digest
            for name, digest in spec["weights"].items()
            if not name.startswith("model")
        }
        path = Path(
            snapshot_download(
                spec["repo"],
                revision=spec["revision"],
                allow_patterns=list(files),
                local_files_only=True,
            )
        )
        io.model_check(path, files)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        ids, spans = worker.tokenize(plan, tokenizer, rows, model)
        if (
            ids.digest != plan["inputs"][model + ".ids.jsonl"]
            or sha256(jsonl(spans)).hexdigest()
            != plan["inputs"][model + ".positions.jsonl"]
        ):
            raise ValueError("Changed inputs")
        copied = [
            r for r in read_rows(folder / f"gpu/{model}.jsonl") if "output_ids" in r
        ]
        if (
            len(copied) != len(expected)
            or {r["request_id"] for r in copied} != expected
        ):
            raise ValueError("Copy coverage mismatch")
        for r in copied:
            text = tokenizer.decode(
                r["output_ids"],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            if r["text"] != text:
                raise ValueError("Changed copy text")
        print(
            model,
            len(rows),
            "prompt and metadata checks,",
            len(copied),
            "decoded responses verified",
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, default=DOC / "observations", nargs="?")
    verify(cli.parse_args().folder)
