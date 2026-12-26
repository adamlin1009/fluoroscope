"""Prepare, launch, and retrieve the paired calibration transfer study once."""

import argparse
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import calibration_worker as worker
import crossover_io as io
import wording_worker as old
from audit_calibration import audit, overlap
from calibration_inputs import STUDY, encode_checked, rows
from cloud_transfer import fetch_all

ROOT = io.ROOT / STUDY
DOC = Path("docs/research/calibration")
PLACEMENT = Path("docs/research/placement/observations")
SOURCES = [
    *old.WORKER,
    *worker.EXTRA,
    *(
        "scripts/" + name + ".py"
        for name in (
            "cloud_transfer",
            "cloud_blocks",
            "modal_runner",
            "calibration_run",
            "calibration_analysis",
            "calibration_composition",
            "calibration_intervals",
            "calibration_precision",
            "placement_analysis",
            "placement_calibration",
            "transfer_uncertainty",
            "reviewer_value",
            "risk_curve",
            "placement_inputs",
            "audit_placement",
            "replay_placement",
            "calibration_recount",
        )
    ),
    "docs/research/calibration/plan.md",
    "docs/research/calibration/coefficients.csv",
    "docs/research/calibration/precision.csv",
    "docs/research/layout/models.json",
    "docs/research/evidence/results/pairs.csv",
    "pyproject.toml",
    "uv.lock",
]


def parent():
    from replay_placement import PIN

    previous = io.read(PLACEMENT / "plan.json")
    if io.sha(PLACEMENT / "plan.json") != PIN or previous["parent"] != worker.PARENT:
        raise ValueError("Unrecognized calibration source")
    root = io.ROOT / io.STUDY
    fits = io.checked(root, worker.PARENT)
    for job in io.jobs(fits):
        name = job[0]
        expected = previous["adapters"][name]
        folder = root / "cuda" / name
        if io.sha(folder / io.RECEIPT) != expected["digest"]:
            raise ValueError("Changed training receipt")
        io.model_check(folder / "final", expected["weights"])
    return {
        k: previous[k]
        for k in ("parent", "model", "revision", "weights", "adapters", "order")
    }


def prepare():
    import calibration_analysis as analysis
    from huggingface_hub import snapshot_download

    from fluoroscope.reviewer.data import jsonl
    from fluoroscope.reviewer.model import tokenizer_for

    if ROOT.exists():
        raise FileExistsError(ROOT)
    plan = parent()
    models = io.read(Path("docs/research/layout/models.json"))
    if models["qwen"] != {
        "repo": plan["model"],
        "revision": plan["revision"],
        "weights": plan["weights"],
    }:
        raise ValueError("Changed Qwen revision")
    target, screen = rows(), rows(True)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / STUDY
        inputs = stage / "inputs"
        inputs.mkdir(parents=True)
        analysis.save(
            inputs / "coefficients.csv", analysis.coefficients(analysis.sources())
        )
        if io.sha(inputs / "coefficients.csv") != io.sha(DOC / "coefficients.csv"):
            raise ValueError("Changed calibration parameters")
        (inputs / "calibration.jsonl").write_bytes(jsonl(target))
        (inputs / "screen.jsonl").write_bytes(jsonl(screen))
        io.write(
            inputs / "audit.json",
            {
                "target": audit(target),
                "screen": audit(screen, True),
                "excluded": overlap(target, screen),
            },
        )
        tokens = {}
        for key in ("qwen", "gemma"):
            spec = models[key]
            path = snapshot_download(
                spec["repo"],
                revision=spec["revision"],
                allow_patterns=list(spec["weights"]),
                local_files_only=True,
            )
            tokenizer = tokenizer_for({"model": path, "revision": None})
            for panel in ("calibration",) if key == "qwen" else ("screen", "gemma"):
                gate = panel == "screen"
                data = encode_checked(tokenizer, screen if gate else target, key, gate)
                tokens[panel] = data.digest
                (inputs / (panel + ".ids.jsonl")).write_bytes(
                    jsonl([data.answers, *data.prompts])
                )
        for file in SOURCES:
            dest = stage / "source" / file
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(file, dest)
        plan.update(
            study=STUDY,
            inputs=io.inventory(inputs),
            sources=io.inventory(stage / "source"),
            placement=io.inventory(PLACEMENT),
            gemma=models["gemma"],
            tokens={"calibration": tokens.pop("calibration")},
            gemma_tokens=tokens,
        )
        io.write(stage / "plan.json", plan)
        worker.check((stage / "plan.json").read_bytes(), io.sha(stage / "plan.json"))
        stage.rename(ROOT)
    print(io.sha(ROOT / "plan.json"))


def checked(pin, live=False):
    raw = (ROOT / "plan.json").read_bytes()
    plan = worker.check(raw, pin)
    if (
        io.inventory(ROOT / "inputs") != plan["inputs"]
        or io.inventory(ROOT / "source") != plan["sources"]
    ):
        raise ValueError("Changed archive")
    if live and (
        {n: io.sha(Path(n)) for n in SOURCES} != plan["sources"]
        or io.inventory(PLACEMENT) != plan["placement"]
    ):
        raise ValueError("Changed active code or calibration data")
    return raw, plan


def submit(raw, pin, limit):
    import modal
    import modal_calibration as runner

    if limit != 20:
        raise ValueError("Check workspace spend limit")
    deadline = time.time() + 1350
    io.write(
        ROOT / "dispatch.json",
        {
            "plan": pin,
            "deadline": deadline,
            "spend_limit_usd": limit,
            "modal": modal.__version__,
        },
    )
    with runner.app.run(detach=True):
        for job in worker.JOBS:
            fn = runner.gemma if job == "gemma" else runner.qwen
            args = () if job == "gemma" else (job,)
            call = fn.spawn(raw, pin, *args, deadline)
            io.write(
                ROOT / (job + ".call.json"),
                {"plan": pin, "app": runner.app.app_id, "call": call.object_id},
            )
            print("Detached", job, flush=True)


def retrieve(plan, pin, job):
    import modal
    from modal_wording import scores

    root = ROOT / "cuda"
    root.mkdir(exist_ok=True)
    dest = root / job
    meta = io.read(ROOT / (job + ".call.json"))
    if meta["plan"] != pin:
        raise ValueError("Incorrect call plan")
    marker = ROOT / (job + ".returned.json")
    if not marker.exists():
        try:
            digest = modal.FunctionCall.from_id(meta["call"]).get(timeout=0)
        except TimeoutError:
            print(job, "pending", flush=True)
            return
        io.write(marker, {"plan": pin, "job": job, "digest": digest})
    receipt = io.read(marker)
    if dest.exists():
        if io.sha(dest / io.RECEIPT) != receipt["digest"]:
            raise ValueError("Receipt changed")
        print(job, "downloaded", flush=True)
        return
    stage = ROOT / (job + ".partial")
    stage.mkdir(exist_ok=True)

    def download(row):
        file, digest = row
        if Path(file).name != file or file in (".", ".."):
            raise ValueError("Unexpected download path")
        path = stage / file
        if not path.exists():
            with TemporaryDirectory(dir=ROOT) as tmp:
                part = Path(tmp) / "part"
                with part.open("xb") as f:
                    for chunk in scores.read_file(f"/{pin}/{job}/{file}"):
                        f.write(chunk)
                if io.sha(part) != digest:
                    raise ValueError("Corrupt download")
                part.rename(path)
        if io.sha(path) != digest:
            raise ValueError("Existing file mismatch")

    download((io.RECEIPT, receipt["digest"]))
    record = io.read(stage / io.RECEIPT)
    files = record["files"]
    expected = {
        "summary.json",
        *(f.replace("/", "-") + ".jsonl" for f in worker.models(plan, job)),
    }
    if job == "gemma":
        expected = {"summary.json", "screen.jsonl"}
        if "gemma.jsonl" in files:
            expected.add("gemma.jsonl")
    if record["job"] != job or record["plan"] != pin or set(files) != expected:
        raise ValueError("Unrecognized job files")
    fetch_all(files.items(), download)
    if io.inventory(stage) != {**files, io.RECEIPT: receipt["digest"]}:
        raise ValueError("Unexpected downloaded inventory")
    stage.rename(dest)
    print(job, "verified", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "submit", "fetch"))
    parser.add_argument("--pin")
    parser.add_argument("--verified-spend-limit", type=int)
    parser.add_argument("--job", choices=worker.JOBS)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        raw, plan = checked(args.pin, live=args.action != "fetch")
        if args.action == "check":
            print(
                "Checked",
                plan["study"],
                len(plan["order"]),
                "Qwen configurations and Gemma screen",
            )
        if args.action == "submit":
            submit(raw, args.pin, args.verified_spend_limit)
        if args.action == "fetch":
            for job in [args.job] if args.job else worker.JOBS:
                retrieve(plan, args.pin, job)
