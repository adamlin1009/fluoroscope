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

PARENT = io.ROOT / io.STUDY
SOURCES = [
    *worker.WORKER,
    "scripts/wording.py",
    "scripts/crossover_analysis.py",
    "scripts/crossover.py",
    "scripts/modal_runner.py",
    "scripts/cloud_blocks.py",
    "scripts/cloud_transfer.py",
    "pyproject.toml",
    "uv.lock",
]


def sources(root):
    study = root.name.removesuffix("-v1")
    return [
        *SOURCES,
        *(
            ["scripts/placement_inputs.py", "scripts/modal_placement.py"]
            if study == "placement"
            else []
        ),
        f"scripts/{study}_analysis.py",
        f"scripts/audit_{study}.py",
        f"docs/research/{study}/plan.md",
        *(
            ["scripts/evidence_source.py", "docs/research/evidence-source/files.csv"]
            if study == "evidence"
            else []
        ),
    ]


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def prepare(root, parent_pin):
    from crossover import snapshot

    from fluoroscope.reviewer.data import jsonl
    from fluoroscope.reviewer.model import tokenizer_for

    inputs_module = worker.input_module(root.name)
    if root.exists():
        raise FileExistsError(root)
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
    if root.name == "selection-v1":
        adapters = {k: v for k, v in adapters.items() if k.startswith("0/")}
    previous = (
        []
        if root.name
        in {"transfer-v1", "reversal-v1", "evidence-v1", "selection-v1", "placement-v1"}
        else rows(PARENT / "inputs" / "eval.jsonl")
    )
    panels_in = inputs_module.panels(previous)
    encoded = inputs_module.encode_panels(
        tokenizer_for({"model": str(snapshot()), "revision": None}), panels_in
    )
    if (
        "original" in encoded
        and encoded["original"].digest != parent["tokens"]["eval.jsonl"]
    ):
        raise ValueError("Different original tokens")
    if "orders" in encoded:
        answers, *tokens = rows(
            PARENT / "cuda" / next(iter(adapters)) / "eval.ids.jsonl"
        )
        archived = dict(zip(parent["requests"], tokens, strict=True))
        current = encoded["orders"]
        originals = {
            r["parent_id"]: ids
            for r, ids in zip(panels_in["orders"], current.prompts, strict=True)
            if r["order"] == "123"
        }
        if (
            answers != current.answers
            or len(originals) * 6 != worker.LAYOUTS[root.name]["orders"]
            or len(originals) * 6 != len(current.prompts)
            or any(archived[k] != v for k, v in originals.items())
        ):
            raise ValueError("Different tokens under the original run order")
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / root.name
        inputs = stage / "inputs"
        inputs.mkdir(parents=True)
        for key, tokens in encoded.items():
            (inputs / f"{key}.jsonl").write_bytes(jsonl(panels_in[key]))
            (inputs / f"{key}.ids.jsonl").write_bytes(
                jsonl([tokens.answers, *tokens.prompts])
            )
            if io.sha(inputs / f"{key}.ids.jsonl") != tokens.digest:
                raise ValueError("Invalid token export")
        hashes = {name: io.sha(Path(name)) for name in sources(root)}
        for name in hashes:
            dest = stage / "source" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(name, dest)
        plan = {k: parent[k] for k in ("model", "revision", "weights")}
        plan.update(
            study=root.name,
            parent=parent_pin,
            order=["base", *adapters],
            adapters=adapters,
            inputs=io.inventory(inputs),
            tokens={k: t.digest for k, t in encoded.items()},
            sources=hashes,
        )
        io.write(stage / "plan.json", plan)
        stage.rename(root)
    print(io.sha(root / "plan.json"))


def checked(root, pin):
    raw = (root / "plan.json").read_bytes()
    if io.sha(root / "plan.json") != pin:
        raise ValueError("Plan mismatch")
    plan = json.loads(raw)
    if (
        plan["study"] != root.name
        or len(plan["order"]) != (5 if root.name == "selection-v1" else 25)
        or len(set(plan["order"])) != len(plan["order"])
        or set(plan["order"]) != {"base", *plan["adapters"]}
        or io.inventory(root / "inputs") != plan["inputs"]
        or io.inventory(root / "source") != plan["sources"]
        or io.sha(PARENT / "plan.json") != plan["parent"]
    ):
        raise ValueError("Updated inputs, fits or sources")
    payload = {
        name: (root / "inputs" / f"{name}.jsonl").read_bytes()
        for name in worker.LAYOUTS[root.name]
    }
    groups = worker.check_payload(plan, payload)
    return raw, plan, payload, groups


def submit(root, raw, pin, plan, payload, limit):
    import modal

    if root.name == "placement-v1":
        import modal_placement as runner
    else:
        import modal_wording as runner

    if limit is None or not 0 <= limit <= 20:
        raise ValueError("Verify workspace spend limit first")
    if {n: io.sha(Path(n)) for n in sources(root)} != plan["sources"]:
        raise ValueError("Source changed since preparation")
    pilot = root.name == "selection-v1"
    deadline = time.time() + (900 if pilot else 2700)
    io.write(
        root / "dispatch.json",
        {
            "plan": pin,
            "deadline": deadline,
            "modal": modal.__version__,
            "spend_limit_usd": limit,
        },
    )
    with modal.enable_output(), runner.app.run(detach=True):
        fn = runner.pilot if pilot else runner.evaluate
        call = fn.spawn(raw, pin, payload, deadline)
        handle = {"app": runner.app.app_id, "call": call.object_id, "plan": pin}
        io.write(root / "submitted.json", handle)
        print("Detached", handle["app"], flush=True)


def expected(plan):
    return {
        "summary.json",
        *(fit.replace("/", "-") + ".jsonl" for fit in plan["order"]),
    }


def fetch(root, plan, pin):
    import modal
    from modal_wording import scores

    meta = io.read(root / "submitted.json")
    if meta["plan"] != pin:
        raise ValueError("Wrong submission")
    marker = root / "returned.json"
    if not marker.exists():
        try:
            digest = modal.FunctionCall.from_id(meta["call"]).get(timeout=0)
        except TimeoutError:
            print("Pending")
            return
        io.write(marker, {"plan": pin, "sha256": digest})
    digest = io.read(marker)["sha256"]
    stage = root / "transfer"
    if (root / "cuda").exists():
        raise FileExistsError("Already downloaded")
    stage.mkdir(exist_ok=True)

    def download(job):
        name, target = job
        dest = stage / name
        if not dest.exists():
            with TemporaryDirectory(dir=root) as tmp:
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
    stage.rename(root / "cuda")
    print("Downloaded and checked", len(record["files"]), "files")


def verified(root, plan, pin, groups):
    scores = root / "cuda"
    receipt = io.read(scores / io.RECEIPT)
    marker = io.read(root / "returned.json")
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
    prompts = [r for key in groups for r in groups[key]]
    data, checks = [], []
    for fit in plan["order"]:
        file = scores / (fit.replace("/", "-") + ".jsonl")
        summary = info["fits"][fit]
        if summary["sha256"] != io.sha(file) or [
            summary["stats"][k]["examples"] for k in groups
        ] != list(worker.LAYOUTS[root.name].values()):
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
        help="Parent digest for prepare, scoring plan digest otherwise",
    )
    parser.add_argument("--verified-spend-limit", type=float)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--study", choices=tuple(worker.LAYOUTS), default="wording-v1")
    args = parser.parse_args()
    root = io.ROOT / args.study
    if args.action == "prepare":
        return prepare(root, args.pin)
    raw, plan, payload, groups = checked(root, args.pin)
    if args.action == "check":
        print(
            len(plan["order"]),
            "models",
            sum(len(r) for r in groups.values()),
            "prompts",
        )
    elif args.action == "submit":
        submit(root, raw, args.pin, plan, payload, args.verified_spend_limit)
    elif args.action == "fetch":
        fetch(root, plan, args.pin)
    else:
        data, checks, info = verified(root, plan, args.pin, groups)
        print("Verified", len(data), "judgments and", len(checks), "direct checks")
        if args.action == "analyze":
            if args.study == "placement-v1":
                from placement_analysis import analyze

                scores = {
                    k: rows(root / "cuda" / (k.replace("/", "-") + ".jsonl"))
                    for k in plan["order"]
                }
                return analyze(
                    groups["placement"], scores, args.out or root / "analysis"
                )
            if args.study == "wording-v1":
                from wording_report import report
            elif args.study == "order-v1":
                from order_report import report
            elif args.study == "ensemble-v1":
                from ensemble_report import report
            elif args.study == "transfer-v1":
                from transfer_report import report
            elif args.study == "evidence-v1":
                from evidence_report import report
            elif args.study == "selection-v1":
                from selection_analysis import report
            else:
                from reversal_report import report
            report(data, checks, info, PARENT, args.out or root / "analysis")


if __name__ == "__main__":
    main()
