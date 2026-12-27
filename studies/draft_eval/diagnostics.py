"""Label-free diagnostics on verified outputs. Retain the parser's original decisions."""

import re
from collections import Counter, defaultdict

from study import HERE, MODELS, WORK, must
from common import put, digest, json_read
from collect import folder, read_blocks
from wire import fingerprint
from prompts import parse, CONTROL, size, WIRE_BYTES


def shape(text):
    parts = text.strip().splitlines()
    if not parts:
        return "empty"
    if text.strip().upper() == "INVALID":
        return "abstention"
    if CONTROL.search(text) or "\ufffd" in text or "\x00" in text:
        return "control or invalid text"
    n = len(re.findall(r"(?i)\bverdict\b", text))
    if n > 1:
        return "multiple markers"
    if not n:
        return "no verdict marker"
    if re.search(r"(?i)\bverdict\b", parts[-1]):
        return "nonconforming final line"
    return "marker before final line"


def conflicting(text):
    return (
        len(
            set(
                re.findall(
                    r"(?i)\bverdict(?:[ \t]*:[ \t]*|[ \t]+)(yes|no)\b",
                    text.replace("**", "").lower(),
                )
            )
        )
        > 1
    )


def channel(k):
    if k.startswith("w"):
        return "writer"
    if k.startswith("fixed."):
        return "fixed_" + channel(k.removeprefix("fixed."))
    if k.startswith("d"):
        return "natural"
    return k if k in ("pooled", "blind") else "advice"


def failures(part):
    from collect import ordered

    body = []
    totals = defaultdict(Counter)
    repeated = defaultdict(set)
    sigs = {}
    for model in MODELS:
        path = folder(part, model)
        receipt = json_read(path / "verified.json")
        must(receipt["run"] == digest(path / "complete.json"), "Unverified generation")
        sigs[model] = digest(path / "verified.json")
        rows = {r["id"]: r for b in read_blocks(part, model) for r in b["entries"]}
        for task, i, s in ordered(part, model):
            r = rows[s["id"]]
            for k, c in r["calls"].items():
                a = c["attempts"]
                name = task + "/" + model + "/" + channel(k)
                count = totals[name]
                count["requests"] += 1
                count["retries"] += len(a) - 1
                count["layout"] += int(bool(c["layout"]))
                count["initial_invalid"] += int(a[0]["answer"] is None)
                count["invalid"] += int(c["vote"] is None)
                count["contradictory_raw"] += int(any(conflicting(at["text"]) for at in a))
                count["contradictory_delivered"] += int(
                    bool(c["delivered"] and conflicting(c["delivered"]))
                )
                for z in a:
                    count["no_eos"] += int(not z["eos"])
                    if not z["sample"]:
                        repeated[model, z["input_hash"]].add(tuple(z["output_ids"]))
                if c["vote"] is not None:
                    continue
                writer = model == "qwen"
                must(all(parse(z["text"], writer) is None for z in a), "Incorrect rejection")
                must(len(a) == 2, "Missing permitted retry")
                tags = [
                    (
                        "writer byte limit"
                        if writer and size(z["text"].strip()) > WIRE_BYTES
                        else shape(z["text"])
                    )
                    for z in a
                ]
                body.append(
                    dict(
                        task=task,
                        rank=i,
                        model=model,
                        key=k,
                        digest=fingerprint(c),
                        stop=[z["eos"] for z in a],
                        formats=tags,
                        lengths=[z["output_tokens"] for z in a],
                    )
                )
    report = dict(
        sources=sigs,
        counts=dict(totals),
        failures=len(body),
        failures_digest=fingerprint(body),
        reasons=dict(Counter(a["formats"][1] for a in body)),
        double_eos=sum(all(a["stop"]) for a in body),
        greedy_collisions=sum(
            c["requests"] + c["retries"] - int(k.endswith("/writer")) * c["requests"]
            for k, c in totals.items()
        )
        - len(repeated),
        different_greedy_outputs=sum(len(v) > 1 for v in repeated.values()),
    )
    put(WORK / "private" / part / "format-cases.json", body)
    put(HERE / ("bridge" if part == "bridge" else "predictions") / "format-audit.json", report)
    return report


if __name__ == "__main__":
    x = failures("bridge")
    print({k: v for k, v in x.items() if k not in ("counts", "sources")})
    print({k: v["invalid"] for k, v in x["counts"].items() if v["invalid"]})
