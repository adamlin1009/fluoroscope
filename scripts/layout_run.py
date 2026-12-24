"""Prepare, submit once, retrieve, and validate the unadapted layout comparison."""

import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import crossover_io as io
import layout_worker as worker
from layout_inputs import encode_rows, rows

ROOT = io.ROOT / "layout-v1"
CATALOG = Path("docs/research/layout/models.json")
SOURCES = [
    *worker.WORKER,
    "scripts/layout_run.py",
    "scripts/layout_analysis.py",
    "scripts/audit_layout.py",
    "docs/research/layout/plan.md",
    str(CATALOG),
    "pyproject.toml",
    "uv.lock",
]


def prepare():
    from huggingface_hub import snapshot_download

    from fluoroscope.reviewer.data import jsonl
    from fluoroscope.reviewer.model import tokenizer_for

    if ROOT.exists():
        raise FileExistsError(ROOT)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / ROOT.name
        inputs = stage / "inputs"
        inputs.mkdir(parents=True)
        models = io.read(CATALOG)
        examples = rows()
        (inputs / "requests.jsonl").write_bytes(jsonl(examples))
        tokens = {}
        for key in worker.ORDER:
            spec = models[key]
            path = snapshot_download(
                spec["repo"],
                revision=spec["revision"],
                allow_patterns=list(spec["weights"]),
                local_files_only=True,
            )
            tokenizer = tokenizer_for({"model": path, "revision": None})
            result = encode_rows(tokenizer, examples, key)
            dest = inputs / f"{key}.ids.jsonl"
            dest.write_bytes(jsonl([result.answers, *result.prompts]))
            tokens[key] = result.digest
            if io.sha(dest) != result.digest:
                raise ValueError("Wrong serialized input")
        for source in SOURCES:
            target = stage / "source" / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        plan = {
            "study": ROOT.name,
            "order": list(worker.ORDER),
            "models": models,
            "tokens": tokens,
            "inputs": io.inventory(inputs),
            "sources": io.inventory(stage / "source"),
        }
        io.write(stage / "plan.json", plan)
        stage.rename(ROOT)
    print(io.sha(ROOT / "plan.json"))


def check(pin):
    raw = (ROOT / "plan.json").read_bytes()
    requests = (ROOT / "inputs/requests.jsonl").read_bytes()
    plan, examples = worker.checked(raw, pin, requests)
    if (
        plan["inputs"] != io.inventory(ROOT / "inputs")
        or io.inventory(ROOT / "source") != plan["sources"]
        or plan["sources"] != {s: io.sha(Path(s)) for s in SOURCES}
        or plan["models"] != io.read(CATALOG)
        or any(
            plan["tokens"][k] != plan["inputs"][f"{k}.ids.jsonl"] for k in worker.ORDER
        )
    ):
        raise ValueError("Changed study files")
    return raw, requests, plan, examples


def submit(raw, pin, requests, limit, cutoff):
    import modal
    import modal_layout as runner

    deadline = time.time() + runner.TIMEOUT + 180
    if limit != 20 or not cutoff or deadline > cutoff:
        raise ValueError("Verify launch time and workspace limit")
    io.write(
        ROOT / "dispatch.json",
        {
            "plan": pin,
            "deadline": deadline,
            "timeout": runner.TIMEOUT,
            "spend_limit_usd": limit,
            "modal": modal.__version__,
        },
    )
    with modal.enable_output(), runner.app.run(detach=True):
        call = runner.evaluate.spawn(raw, pin, requests, deadline)
        io.write(
            ROOT / "submitted.json",
            {"app": runner.app.app_id, "call": call.object_id, "plan": pin},
        )


def receipt(folder, pin):
    marker = io.read(ROOT / "returned.json")
    meta = io.read(folder / io.RECEIPT)
    if (
        marker != {"plan": pin, "sha256": io.sha(folder / io.RECEIPT)}
        or meta["plan"] != pin
        or set(meta["files"]) != {"summary.json", *(k + ".jsonl" for k in worker.ORDER)}
    ):
        raise ValueError("Wrong receipt or coverage")
    return meta["files"]


def fetch(pin):
    import modal
    from modal_layout import scores

    meta = io.read(ROOT / "submitted.json")
    if meta["plan"] != pin or (ROOT / "cuda").exists():
        raise ValueError("Mismatched or downloaded call")
    marker = ROOT / "returned.json"
    if not marker.exists():
        try:
            digest = modal.FunctionCall.from_id(meta["call"]).get(timeout=0)
        except TimeoutError:
            print("Pending")
            return
        io.write(marker, {"plan": pin, "sha256": digest})
    stage = ROOT / "transfer"
    stage.mkdir(exist_ok=True)

    def download(name, digest):
        dest = stage / name
        if not dest.exists():
            with TemporaryDirectory(dir=ROOT) as tmp:
                part = Path(tmp) / "part"
                with part.open("xb") as f:
                    for chunk in scores.read_file(f"/{pin}/{name}"):
                        f.write(chunk)
                if io.sha(part) != digest:
                    raise ValueError("Corrupt transfer")
                part.rename(dest)
        if io.sha(dest) != digest:
            raise ValueError("Changed file")

    download(io.RECEIPT, io.read(marker)["sha256"])
    for name, digest in receipt(stage, pin).items():
        download(name, digest)
    stage.rename(ROOT / "cuda")
    print("Retrieved all results")


def verify(plan, pin, examples):
    folder = ROOT / "cuda"
    files = receipt(folder, pin)
    summary = io.read(folder / "summary.json")
    if (
        io.inventory(folder) != {**files, io.RECEIPT: io.sha(folder / io.RECEIPT)}
        or summary["plan"] != pin
        or summary["tokens"] != plan["tokens"]
        or "L40S" not in summary["gpu"]
        or set(summary["fits"]) != set(worker.ORDER)
    ):
        raise ValueError("Mismatched worker result")
    data = []
    perf = []
    for key in worker.ORDER:
        stats = summary["fits"][key]
        if (
            stats["examples"] != len(examples)
            or stats["architecture"] != worker.ARCH[key]
            or stats["prompt_tokens"] != len(examples) * worker.LAYOUTS[key].width
        ):
            raise ValueError("Wrong scoring layout")
        perf.append({"model": key, **stats})
        records = [
            json.loads(x) for x in (folder / f"{key}.jsonl").read_bytes().splitlines()
        ]
        worker.predictions(key, records, examples)
        data.extend(
            {
                "model": key,
                **{k: r[k] for k in ("request_id", "logp_yes", "logp_no", "top_token")},
            }
            for r in records
        )
    for name, records in (("trials", data), ("performance", perf)):
        with (ROOT / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print("Verified", len(data), "decisions")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "check", "submit", "fetch", "verify"])
    p.add_argument("--pin")
    p.add_argument("--verified-spend-limit", type=float)
    p.add_argument(
        "--cutoff", type=int, help="Latest permissible worker finish, Unix timestamp"
    )
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        raw, requests, plan, examples = check(args.pin)
        if args.action == "submit":
            submit(raw, args.pin, requests, args.verified_spend_limit, args.cutoff)
        elif args.action == "fetch":
            fetch(args.pin)
        elif args.action == "verify":
            verify(plan, args.pin, examples)
        else:
            print(
                "Verified",
                len(examples),
                "requests and",
                len(worker.ORDER),
                "model inventories",
            )
