"""Open-model worker for the fixed-target development panel."""

import json
from hashlib import sha256
from itertools import batched
from pathlib import Path
from time import perf_counter

import crossover_io as io
import layout_worker as layout
from centered_inputs import open_rows, requests, token_audit

WORKER = [
    *layout.WORKER,
    "scripts/centered_inputs.py",
    "scripts/centered_worker.py",
    "scripts/modal_centered.py",
    "scripts/isolation_inputs.py",
]
BATCH = 8


def checked(raw, pin, cases):
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Wrong plan")
    plan = json.loads(raw)
    if (
        plan["study"] not in ("centered-v1", "isolation-v1")
        or set(plan["models"]) != set(layout.ORDER)
        or sha256(cases).hexdigest() != plan["inputs"]["cases.json"]
    ):
        raise ValueError("Wrong cases or model panel")
    return plan


def panel(plan, cases):
    if plan["study"] == "isolation-v1":
        from isolation_inputs import requests as ablations

        return ablations(json.loads(cases))
    return requests(json.loads(cases))


def tokenize(plan, tokenizer, rows, key):
    if plan["study"] == "isolation-v1":
        from layout_inputs import LAYOUTS

        from fluoroscope.reviewer.model import encode

        tokens = encode(tokenizer, rows)
        yes, no = LAYOUTS[key].answers
        if tokens.answers != {"YES": [yes], "NO": [no]}:
            raise ValueError("Wrong boundary")
        return tokens, [
            {"request_id": row["request_id"], "length": len(p)}
            for row, p in zip(rows, tokens.prompts, strict=True)
        ]
    return token_audit(tokenizer, rows, key)


def generate(model, tokenizer, pairs):
    import torch

    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    results = []
    with torch.inference_mode():
        for batch in batched(pairs, BATCH):
            rows, prompts = zip(*batch, strict=True)
            width = max(map(len, prompts))
            ids = torch.tensor(
                [[pad] * (width - len(p)) + p for p in prompts], device=model.device
            )
            lengths = torch.tensor(list(map(len, prompts)), device=model.device)
            mask = torch.arange(width, device=model.device) >= width - lengths[:, None]
            output = model.generate(
                input_ids=ids,
                attention_mask=mask.long(),
                do_sample=False,
                num_beams=1,
                max_new_tokens=24,
                pad_token_id=pad,
                use_cache=True,
                disable_compile=True,
                return_dict_in_generate=False,
            )
            for row, suffix in zip(rows, output[:, width:].tolist(), strict=True):
                end = next(
                    (i + 1 for i, t in enumerate(suffix) if t in stops), len(suffix)
                )
                text = tokenizer.decode(
                    suffix[:end],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                results.append(
                    {
                        "request_id": row["request_id"],
                        "text": text,
                        "output_ids": suffix[:end],
                    }
                )
    return results


def validate(key, rows, records):
    by_id = {p["request_id"]: p for p in records}
    if len(by_id) != len(records) or set(by_id) != {r["request_id"] for r in rows}:
        raise ValueError("Changed response panel")
    direct = [r for r in rows if r["procedure"] == "direct"]
    layout.predictions(key, [by_id[r["request_id"]] for r in direct], direct)
    for row in rows:
        if row["procedure"] == "copy":
            pred = by_id[row["request_id"]]
            if (
                not isinstance(pred["text"], str)
                or not 1 <= len(pred["output_ids"]) <= 24
                or any(type(t) is not int or t < 0 for t in pred["output_ids"])
            ):
                raise ValueError("Invalid generation record")


def run(plan, cases, cache, temp, out):
    import torch
    from crossover_worker import _hardware, _release
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    from fluoroscope.reviewer.data import jsonl
    from fluoroscope.reviewer.model import Inputs, score, tokenizer_for
    from fluoroscope.reviewer.run import environment

    start = perf_counter()
    full = panel(plan, cases)
    if sha256(jsonl(full)).hexdigest() != plan["inputs"]["requests.jsonl"]:
        raise ValueError("Prompt mismatch")
    rows = open_rows(full)
    info = {
        "gpu": _hardware("cuda", False),
        "environment": environment(),
        "cuda": torch.version.cuda,
        "batch": BATCH,
        "fits": {},
    }
    for key in layout.ORDER:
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
        tokenizer = tokenizer_for({"model": str(path), "revision": None})
        inputs, positions = tokenize(plan, tokenizer, rows, key)
        if (
            inputs.digest != plan["inputs"][f"{key}.ids.jsonl"]
            or sha256(jsonl(positions)).hexdigest()
            != plan["inputs"][f"{key}.positions.jsonl"]
        ):
            raise ValueError("Changed tokens or offsets")
        print("Verified files, tokens and metadata", key, flush=True)
        torch.cuda.reset_peak_memory_stats()
        model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map="cuda",
            local_files_only=True,
            trust_remote_code=False,
        ).eval()
        if (
            model.config.model_type != layout.ARCH[key]
            or model.dtype != torch.bfloat16
            or model.device.type != "cuda"
        ):
            raise ValueError("Wrong model, dtype or device")
        direct = [
            (r["request_id"], p)
            for r, p in zip(rows, inputs.prompts, strict=True)
            if r["procedure"] == "direct"
        ]
        ids, prompts = zip(*direct, strict=True)
        copies = [
            (r, p)
            for r, p in zip(rows, inputs.prompts, strict=True)
            if r["procedure"] == "copy"
        ]
        torch.cuda.synchronize()
        ready = perf_counter()
        records, _ = score(
            model, Inputs(list(prompts), inputs.answers), list(ids), BATCH
        )
        torch.cuda.synchronize()
        middle = perf_counter()
        generated = generate(model, tokenizer, copies)
        torch.cuda.synchronize()
        end = perf_counter()
        records.extend(generated)
        validate(key, rows, records)
        (out / f"{key}.jsonl").write_bytes(jsonl(records))
        info["fits"][key] = {
            "elapsed_s": end - begin,
            "direct_s": middle - ready,
            "generation_s": end - middle,
            "input_tokens": sum(map(len, inputs.prompts)),
            "output_tokens": sum(len(g["output_ids"]) for g in generated),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "attention": model.config._attn_implementation,
            "architecture": model.config.model_type,
            "tokens": inputs.digest,
        }
        io.write(out / f"{key}.json", info["fits"][key])
        del model, inputs
        _release("cuda")
        print("Scored", key, len(records), flush=True)
    info["seconds"] = perf_counter() - start
    return info
