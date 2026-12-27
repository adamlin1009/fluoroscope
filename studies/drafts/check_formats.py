"""Inspect delivery failures without displaying any answer or opening labels."""

import argparse
import re
from collections import Counter
from functools import lru_cache

from common import BASE, HERE, MODELS, digest, encode, json_read, put, sha
from formatting import restore_layout
from pilot import validate
from prompts import parse, render, repair
from roster import PUBLIC, ROOT, readout


@lru_cache
def tokenizer(role):
    from mlx_lm.utils import load_tokenizer

    p = BASE / "models" / role
    for filename, expected in json_read(HERE / "checksums" / (role + ".json"))["mlx_files"].items():
        if filename.endswith(".safetensors"):
            continue
        if digest(p / filename) != expected:
            raise ValueError("Tokenizer identity changed")
    return load_tokenizer(p, eos_token_ids=json_read(p / "config.json")["eos_token_id"])


def shape(s):
    lines = s.strip().splitlines()
    if not lines:
        return "empty"
    if s.strip().upper() == "INVALID":
        return "abstention"
    count = len(re.findall(r"(?i)\bverdict\b", s))
    if count > 1:
        return "multiple markers"
    if not count:
        return "no verdict marker"
    if re.search(r"(?i)\bverdict\b", lines[-1]):
        return "nonconforming final line"
    return "marker before final line"


def investigate(stage):
    if (ROOT / "label-access.json").exists():
        raise ValueError("Review before label access")
    info = validate(stage)
    path = PUBLIC / (stage + ".json")
    if json_read(path) != info:
        raise ValueError("Receipt check failed")
    issues = []
    for t, stat in info["stats"].items():
        for model in MODELS:
            for index in range(stat["items"]):
                b = readout(model, t, index)
                for slot, c in b["calls"].items():
                    if c["vote"] is not None:
                        continue
                    role = (
                        "natural"
                        if slot[0] in ("w", "d")
                        else "unaided"
                        if slot == "blind"
                        else "advice"
                    )
                    a = c["attempts"]
                    assert len(a) == 2 and a[1]["message"] == repair(a[0]["text"])
                    writer = model == "qwen"
                    assert not restore_layout(a[0]["text"], writer)
                    tok = tokenizer(model)
                    stop = set(tok.eos_token_ids)
                    if model == "gemma":
                        stop.add(107)
                    for part in a:
                        ids = render(tok, part["message"])
                        assert (
                            sha(encode(ids)) == part["input_hash"]
                            and len(ids) == part["input_tokens"]
                        )
                        assert len(ids) + 80 <= (4096 if model == "gemma" else 8192)
                        gen = part["output_ids"]
                        assert (
                            len(gen) == part["output_tokens"] and (gen[-1] in stop) == part["eos"]
                        )
                        assert not any(v in stop for v in gen[:-1])
                        assert part["eos"] or len(gen) == 80
                        assert (
                            tok.decode(gen[:-1] if part["eos"] else gen, skip_special_tokens=False)
                            == part["text"]
                        )
                        assert parse(part["text"], writer) is None
                    issues.append(
                        {
                            "task": t,
                            "rank": index,
                            "model": model,
                            "slot": slot,
                            "role": role,
                            "before": shape(a[0]["text"]),
                            "after": shape(a[1]["text"]),
                            "stop": [r["eos"] for r in a],
                            "output_tokens": [r["output_tokens"] for r in a],
                            "raw_digest": sha(encode(c)),
                        }
                    )
    result = {"receipt_sha256": digest(path), "failures": issues}
    put(PUBLIC / (stage + ".technical-check.json"), result)
    print(
        "role",
        Counter(x["role"] for x in issues),
        "normal stops",
        sum(all(x["stop"]) for x in issues),
        "of",
        len(issues),
    )
    print(
        "natural formats",
        Counter((x["before"], x["after"]) for x in issues if x["role"] == "natural"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["tiny", "rest"])
    investigate(p.parse_args().stage)
