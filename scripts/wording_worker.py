"""Score the fixed wording panels with fresh model loads on one L40S."""

import json
import math
import time
from hashlib import sha256
from pathlib import Path

import crossover_io as io

LAYOUTS = {
    "wording-v1": {"original": 800, "novel": 1600, "checks": 16},
    "order-v1": {"orders": 2472},
    "ensemble-v1": {"orders": 2328},
    "transfer-v1": {"transfer": 3200, "checks": 32},
    "reversal-v1": {"reversal": 1600, "checks": 16},
    "evidence-v1": {"evidence": 1050},
    "selection-v1": {"selection": 768},
    "placement-v1": {"placement": 2880},
}
WORKER = [
    *io.SOURCE,
    "scripts/crossover_io.py",
    "scripts/wording_inputs.py",
    "scripts/order_inputs.py",
    "scripts/ensemble_inputs.py",
    "scripts/transfer_inputs.py",
    "scripts/transfer_lines.py",
    "scripts/reversal_inputs.py",
    "scripts/evidence_inputs.py",
    "scripts/selection_inputs.py",
    "scripts/check_run_positions.py",
    "scripts/wording_worker.py",
    "scripts/modal_wording.py",
]


def input_module(study):
    if study == "wording-v1":
        import wording_inputs as inputs
    elif study == "order-v1":
        import order_inputs as inputs
    elif study == "ensemble-v1":
        import ensemble_inputs as inputs
    elif study == "transfer-v1":
        import transfer_inputs as inputs
    elif study == "reversal-v1":
        import reversal_inputs as inputs
    elif study == "evidence-v1":
        import evidence_inputs as inputs
    elif study == "placement-v1":
        import placement_inputs as inputs
    elif study == "calibration-v1":
        import calibration_inputs as inputs
    elif study == "selection-v1":
        import selection_inputs as inputs
    else:
        raise ValueError("Unknown scoring study")
    return inputs


def validate(rows, prompts):
    if len(rows) != len(prompts) or not rows:
        raise ValueError("Incomplete scores")
    for row, prompt in zip(rows, prompts, strict=True):
        y, n, top = row["logp_yes"], row["logp_no"], row["top_token"]
        if (
            set(row) != {"logp_yes", "logp_no", "request_id", "verdict", "top_token"}
            or row["request_id"] != prompt["request_id"]
            or not all(math.isfinite(v) and v <= 0 for v in (y, n))
            or row["verdict"] != ("YES" if y > n else "NO")
            or type(top) is not int
            or not 0 <= top < 151936
            or (top == 14004 and y < n)
            or (top == 8996 and n < y)
        ):
            raise ValueError("Invalid prediction or changed request")


def check_payload(plan, payload):
    # The calibration study has its own launcher and an additional model screen.
    layout = (
        {"calibration": 9600}
        if plan["study"] == "calibration-v1"
        else LAYOUTS[plan["study"]]
    )
    if plan["study"] == "selection-v1":
        fits = {
            f"0/{sentence}-{arm}"
            for sentence in ("wish", "mention")
            for arm in ("balanced", "skewed")
        }
        if (
            set(plan["adapters"]) != fits
            or len(plan["order"]) != 5
            or set(plan["order"]) != {"base", *fits}
            or plan["order"][0] != "base"
        ):
            raise ValueError("Selection pilot requires base and matched block zero")
    if set(payload) != set(layout):
        raise ValueError("Missing panel")
    groups = {}
    for name, size in layout.items():
        data = payload[name]
        if sha256(data).hexdigest() != plan["inputs"][name + ".jsonl"]:
            raise ValueError("Changed prompts")
        groups[name] = [json.loads(line) for line in data.splitlines()]
        if len(groups[name]) != size:
            raise ValueError("Wrong panel size")
    return groups


def run(plan, payload, model_dir, parent, out):
    import torch
    from crossover_worker import _hardware, _measured, _release
    from peft import PeftModel

    from fluoroscope.reviewer.data import jsonl
    from fluoroscope.reviewer.model import load_base, score, tokenizer_for
    from fluoroscope.reviewer.run import environment

    started = time.perf_counter()
    gpu = _hardware("cuda", False)
    groups = check_payload(plan, payload)
    io.model_check(model_dir, plan["weights"])
    paths = {}
    for fit, adapter in plan["adapters"].items():
        folder = parent / adapter["folder"]
        if (
            io.sha(folder / io.RECEIPT) != adapter["digest"]
            or io.read(folder / io.RECEIPT)["job"] != fit
        ):
            raise ValueError("Wrong fit receipt")
        paths[fit] = folder / "final"
        io.model_check(paths[fit], adapter["weights"])
    config = {
        "model": str(model_dir),
        "revision": None,
        "dtype": "bfloat16",
        "device": "cuda",
    }
    inputs = input_module(plan["study"]).encode_panels(tokenizer_for(config), groups)
    if {k: v.digest for k, v in inputs.items()} != plan["tokens"]:
        raise ValueError("Token mismatch")
    prompts = [r for k in groups for r in groups[k]]
    meta = {
        "gpu": gpu,
        "environment": environment(),
        "cuda": torch.version.cuda,
        "tokens": plan["tokens"],
        "fits": {},
    }
    for fit in plan["order"]:
        before = time.perf_counter()
        model = load_base(config)
        if fit != "base":
            model = PeftModel.from_pretrained(
                model, paths[fit], local_files_only=True, strict_adapter_check="error"
            )
        if model.device.type != "cuda" or model.dtype != torch.bfloat16:
            raise ValueError("Wrong device or dtype")
        rows = []
        stats = {}
        for k in groups:
            keys = [r["request_id"] for r in groups[k]]
            with _measured(config, inputs[k], stats, k):
                part, _ = score(model, inputs[k], keys, 8)
            rows.extend(part)
        validate(rows, prompts)
        file = out / (fit.replace("/", "-") + ".jsonl")
        file.write_bytes(jsonl(rows))
        del model
        _release("cuda")
        meta["fits"][fit] = {
            "elapsed_s": time.perf_counter() - before,
            "stats": stats,
            "sha256": io.sha(file),
        }
        print("Scored", fit, flush=True)
    meta["seconds"] = time.perf_counter() - started
    return meta


def verify_source(plan):
    for name in WORKER:
        if io.sha(Path("/root") / name.split("/", 1)[1]) != plan["sources"][name]:
            raise ValueError(f"Changed worker code {name}")
