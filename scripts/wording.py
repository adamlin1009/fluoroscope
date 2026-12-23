"""Prepare, run, recover and verify a scoring-only comparison on saved adapters."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import crossover_io as io
import wording_worker as worker
from cloud_transfer import fetch_all

ROOT = io.ROOT / "wording-v1"
PARENT = io.ROOT / io.STUDY
SOURCES = [
    *worker.WORKER,
    "scripts/wording.py",
    "scripts/wording_analysis.py",
    "scripts/audit_wording.py",
    "scripts/crossover_analysis.py",
    "scripts/crossover.py",
    "scripts/modal_runner.py",
    "scripts/cloud_blocks.py",
    "scripts/cloud_transfer.py",
    "pyproject.toml",
    "uv.lock",
    "docs/research/wording/plan.md",
]


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def prepare(parent_pin):
    from crossover import snapshot
    from wording_inputs import encode_panels, panels

    from fluoroscope.reviewer.data import jsonl
    from fluoroscope.reviewer.model import tokenizer_for

    if ROOT.exists():
        raise FileExistsError(ROOT)
    parent = io.checked(PARENT, parent_pin)
    returned = io.read(max(PARENT.glob("dispatch-*/returned.json")))
    if parent["study"] != io.STUDY or returned["plan"] != parent_pin:
        raise ValueError("Wrong crossover study")
    adapters = {}
    for job in io.jobs(parent):
        name = job[0]
        folder = PARENT / "cuda" / name
        info = io.verify(folder, parent, parent_pin, job, "cuda")
        ref = returned["records"][name]
        if io.sha(folder / io.RECEIPT) != ref["digest"]:
            raise ValueError("Different parent fit")
        adapters[name] = {**ref, "weights": info["adapters"]["final"]}
    if len(adapters) != 24:
        raise ValueError("Incomplete crossover")
    panels_in = panels(rows(PARENT / "inputs" / "eval.jsonl"))
    encoded = encode_panels(
        tokenizer_for({"model": str(snapshot()), "revision": None}), panels_in
    )
    if encoded["original"].digest != parent["tokens"]["eval.jsonl"]:
        raise ValueError("Different original tokens")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / ROOT.name
        inputs = stage / "inputs"
        inputs.mkdir(parents=True)
        for key, tokens in encoded.items():
            (inputs / f"{key}.jsonl").write_bytes(jsonl(panels_in[key]))
            (inputs / f"{key}.ids.jsonl").write_bytes(
                jsonl([tokens.answers, *tokens.prompts])
            )
            if io.sha(inputs / f"{key}.ids.jsonl") != tokens.digest:
                raise ValueError("Invalid token export")
        sources = {name: io.sha(Path(name)) for name in SOURCES}
        for name in sources:
            dest = stage / "source" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(name, dest)
        plan = {k: parent[k] for k in ("model", "revision", "weights")}
        plan.update(
            study=ROOT.name,
            parent=parent_pin,
            order=["base", *adapters],
            adapters=adapters,
            inputs=io.inventory(inputs),
            tokens={k: t.digest for k, t in encoded.items()},
            sources=sources,
        )
        io.write(stage / "plan.json", plan)
        stage.rename(ROOT)
    print(io.sha(ROOT / "plan.json"))


def checked(pin):
    raw = (ROOT / "plan.json").read_bytes()
    if io.sha(ROOT / "plan.json") != pin:
        raise ValueError("Plan mismatch")
    plan = json.loads(raw)
    if (
        plan["study"] != ROOT.name
        or len(plan["order"]) != 25
        or len(set(plan["order"])) != 25
        or set(plan["order"]) != {"base", *plan["adapters"]}
        or io.inventory(ROOT / "inputs") != plan["inputs"]
        or io.inventory(ROOT / "source") != plan["sources"]
        or io.sha(PARENT / "plan.json") != plan["parent"]
    ):
        raise ValueError("Updated inputs, fits or sources")
    payload = {
        name: (ROOT / "inputs" / f"{name}.jsonl").read_bytes() for name in worker.PANELS
    }
    groups = worker.check_payload(plan, payload)
    return raw, plan, payload, groups


def submit(raw, pin, plan, payload, limit):
    import modal
    import modal_wording as runner

    if limit is None or not 0 <= limit <= 20:
        raise ValueError("Verify workspace spend limit first")
    if {n: io.sha(Path(n)) for n in SOURCES} != plan["sources"]:
        raise ValueError("Source changed since preparation")
    deadline = time.time() + 2700
    io.write(
        ROOT / "dispatch.json",
        {
            "plan": pin,
            "deadline": deadline,
            "modal": modal.__version__,
            "spend_limit_usd": limit,
        },
    )
    with modal.enable_output(), runner.app.run(detach=True):
        call = runner.evaluate.spawn(raw, pin, payload, deadline)
        handle = {"app": runner.app.app_id, "call": call.object_id, "plan": pin}
        io.write(ROOT / "submitted.json", handle)
        print("Detached", handle["app"], flush=True)


def expected(plan):
    return {
        "summary.json",
        *(fit.replace("/", "-") + ".jsonl" for fit in plan["order"]),
    }


def fetch(plan, pin):
    import modal
    from modal_wording import scores

    meta = io.read(ROOT / "submitted.json")
    if meta["plan"] != pin:
        raise ValueError("Wrong submission")
    marker = ROOT / "returned.json"
    if not marker.exists():
        try:
            digest = modal.FunctionCall.from_id(meta["call"]).get(timeout=0)
        except TimeoutError:
            print("Pending")
            return
        io.write(marker, {"plan": pin, "sha256": digest})
    digest = io.read(marker)["sha256"]
    stage = ROOT / "transfer"
    if (ROOT / "cuda").exists():
        raise FileExistsError("Already downloaded")
    stage.mkdir(exist_ok=True)

    def download(job):
        name, target = job
        dest = stage / name
        if not dest.exists():
            with TemporaryDirectory(dir=ROOT) as tmp:
                part = Path(tmp) / "incoming"
                with part.open("xb") as f:
                    for chunk in scores.read_file(f"/{pin}/{name}"):
                        f.write(chunk)
                if io.sha(part) != target:
                    raise ValueError(f"Failed transfer of {name}")
                part.rename(dest)
        if io.sha(dest) != target:
            raise ValueError("Bad existing transfer")

    download((io.RECEIPT, digest))
    record = io.read(stage / io.RECEIPT)
    if record["plan"] != pin or set(record["files"]) != expected(plan):
        raise ValueError("Unexpected result set")
    fetch_all(record["files"].items(), download)
    stage.rename(ROOT / "cuda")
    print("Downloaded and checked", len(record["files"]), "files")


def verified(plan, pin, groups):
    scores = ROOT / "cuda"
    receipt = io.read(scores / io.RECEIPT)
    marker = io.read(ROOT / "returned.json")
    if (
        marker != {"plan": pin, "sha256": io.sha(scores / io.RECEIPT)}
        or receipt["plan"] != pin
        or set(receipt["files"]) != expected(plan)
        or io.inventory(scores) != {**receipt["files"], io.RECEIPT: marker["sha256"]}
    ):
        raise ValueError("Incomplete or changed score files")
    info = io.read(scores / "summary.json")
    if (
        info["tokens"] != plan["tokens"]
        or info["plan"] != pin
        or "L40S" not in info["gpu"]
        or set(info["fits"]) != set(plan["order"])
    ):
        raise ValueError("Summary mismatch")
    prompts = [r for key in worker.PANELS for r in groups[key]]
    data, checks = [], []
    for fit in plan["order"]:
        file = scores / (fit.replace("/", "-") + ".jsonl")
        summary = info["fits"][fit]
        if summary["sha256"] != io.sha(file) or [
            summary["stats"][k]["examples"] for k in worker.PANELS
        ] != list(worker.SIZES):
            raise ValueError("Wrong score coverage")
        predictions = rows(file)
        worker.validate(predictions, prompts)
        for p, r in zip(prompts, predictions, strict=True):
            target = data if "case" in p else checks
            target.append({**p, **r, "fit": fit})
    return data, checks, info


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "check", "submit", "fetch", "verify", "analyze")
    )
    parser.add_argument(
        "--pin",
        required=True,
        help="Parent digest for prepare, wording digest otherwise",
    )
    parser.add_argument("--verified-spend-limit", type=float)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis")
    args = parser.parse_args()
    if args.action == "prepare":
        return prepare(args.pin)
    raw, plan, payload, groups = checked(args.pin)
    if args.action == "check":
        print(
            len(plan["order"]),
            "models",
            sum(len(r) for r in groups.values()),
            "prompts",
        )
    elif args.action == "submit":
        submit(raw, args.pin, plan, payload, args.verified_spend_limit)
    elif args.action == "fetch":
        fetch(plan, args.pin)
    else:
        data, checks, info = verified(plan, args.pin, groups)
        print("Verified", len(data), "judgments and", len(checks), "direct checks")
        if args.action == "analyze":
            from wording_report import report

            report(data, checks, info, PARENT, args.out)


if __name__ == "__main__":
    main()
