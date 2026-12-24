"""Validate and run the fixed, unadapted three-checkpoint layout comparison."""

import json
import math
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import crossover_io as io
from layout_inputs import LAYOUTS, encode_rows, rows

ORDER = ("qwen", "gemma", "llama")
ARCH = {"qwen": "qwen3", "gemma": "gemma2", "llama": "llama"}
WORKER = [
    *io.SOURCE,
    *[
        f"scripts/{name}.py"
        for name in (
            "crossover_io",
            "modal_runner",
            "cloud_blocks",
            "wording_inputs",
            "evidence_inputs",
            "selection_inputs",
            "layout_inputs",
            "layout_worker",
            "modal_layout",
        )
    ],
]


def checked(raw, pin, requests):
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Wrong plan")
    plan = json.loads(raw)
    if (
        plan["study"] != "layout-v1"
        or plan["order"] != list(ORDER)
        or set(plan["models"]) != set(ORDER)
        or set(plan["tokens"]) != set(ORDER)
        or sha256(requests).hexdigest() != plan["inputs"]["requests.jsonl"]
    ):
        raise ValueError("Changed input plan")
    examples = rows()
    if examples != [json.loads(line) for line in requests.splitlines()]:
        raise ValueError("Layout requests do not reproduce")
    return plan, examples


def predictions(key, records, examples):
    yes, no = LAYOUTS[key].answers
    for r, p in zip(records, examples, strict=True):
        y, n, top = r["logp_yes"], r["logp_no"], r["top_token"]
        if (
            r["request_id"] != p["request_id"]
            or not all(math.isfinite(x) and x <= 0 for x in (y, n))
            or r["verdict"] != ("YES" if y > n else "NO")
            or type(top) is not int
            or not 0 <= top < {"qwen": 151936, "gemma": 256000, "llama": 128256}[key]
            or (top == yes and y < n)
            or (top == no and n < y)
        ):
            raise ValueError("Invalid response or request order")


def run(plan, examples, cache, temp, out):
    import torch
    from crossover_worker import _hardware, _measured, _release
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    from fluoroscope.reviewer.data import jsonl
    from fluoroscope.reviewer.model import score, tokenizer_for
    from fluoroscope.reviewer.run import environment

    start = perf_counter()
    gpu = _hardware("cuda", False)
    info = {
        "environment": environment(),
        "gpu": gpu,
        "cuda": torch.version.cuda,
        "tokens": plan["tokens"],
        "fits": {},
    }
    ids = [r["request_id"] for r in examples]
    for key in ORDER:
        begin = perf_counter()
        spec = plan["models"][key]
        print("Preparing", key, flush=True)
        if key == "qwen":
            path = (
                Path(cache)
                / ("models--" + spec["repo"].replace("/", "--"))
                / "snapshots"
                / spec["revision"]
            )
        else:
            path = Path(
                snapshot_download(
                    spec["repo"],
                    revision=spec["revision"],
                    token=False,
                    cache_dir=temp,
                    allow_patterns=list(spec["weights"]),
                    max_workers=4,
                )
            )
        io.model_check(path, spec["weights"])
        inputs = encode_rows(
            tokenizer_for({"model": str(path), "revision": None}), examples, key
        )
        if inputs.digest != plan["tokens"][key]:
            raise ValueError("Changed token IDs")
        print("Verified files and tokens", key, flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map="cuda",
            local_files_only=True,
            trust_remote_code=False,
        ).eval()
        if (
            model.config.model_type != ARCH[key]
            or model.dtype != torch.bfloat16
            or model.device.type != "cuda"
        ):
            raise ValueError("Wrong model, dtype or device")
        stats = {}
        with _measured({"device": "cuda"}, inputs, stats, "layout"):
            records, _ = score(model, inputs, ids, 8)
        predictions(key, records, examples)
        (out / f"{key}.jsonl").write_bytes(jsonl(records))
        info["fits"][key] = {
            **stats["layout"],
            "elapsed_s": perf_counter() - begin,
            "attention": model.config._attn_implementation,
            "architecture": model.config.model_type,
        }
        del model, inputs
        _release("cuda")
        print("Scored", key, len(records), flush=True)
    info["seconds"] = perf_counter() - start
    return info
