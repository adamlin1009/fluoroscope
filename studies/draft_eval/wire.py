"""Inference-only schema and the shared deterministic part of CPU and CUDA collection.

Only these functions, the CUDA backend and four frozen pilot helper modules are
installed in the GPU container. No scoring code, label or data files are mounted.
"""

import math
from common import MODELS, encode, sha
from formatting import delivery, restore_layout
from prompts import CHAT, MAX_NEW, LIMIT, parse, repair
from roster import make_requests

CHUNK = 64
END = {
    "qwen": [151643, 151645],
    "llama": [128001, 128008, 128009],
    "gemma": [1, 107],
    "mistral": [2],
}


def require(flag, explanation):
    if not flag:
        raise ValueError(explanation)


def fingerprint(obj):
    return sha(encode(obj))


def verify_wire(rows, part, model):
    require(part in ("bridge", "evaluation") and model in MODELS, "Unexpected acquisition type")
    expected = {"id", "task"}
    if model != "qwen":
        expected.add("drafts")
        if part == "bridge":
            expected.add("saved")
    ids = set()
    require(type(rows) is list and bool(rows), "No blind inputs")
    for r in rows:
        require(set(r) == expected, "Only allowlisted input fields may travel")
        require(all(type(r[k]) is str and r[k].strip() for k in ("id", "task")), "Bad source")
        require(r["id"] not in ids, "Duplicate ID")
        ids.add(r["id"])
        for k in expected - {"task", "id"}:
            texts = r[k]
            require(
                type(texts) is list
                and len(texts) == 3
                and all(
                    v is None or (type(v) is str and parse(v, True) is not None) for v in texts
                ),
                "Malformed writer output",
            )


def batches(rows):
    """Keep one isolated two-source sentinel and stable chunk membership on resume."""
    yield rows[:2]
    for i in range(2, len(rows), CHUNK):
        yield rows[i : i + CHUNK]


def queries(model, row):
    if model == "qwen":
        return make_requests(row, model, "qwen")
    out = []
    for k in ("drafts", "saved"):
        if k not in row:
            continue
        d = [{"delivered": t} for t in row[k]]
        items = make_requests(row, model, model, d)
        if model == "gemma":
            items += make_requests(row, model, "pooled", d)
        for key, text, seed in items:
            if k == "saved" and key in ("blind", "yes", "no"):
                continue
            out.append((("fixed." if k == "saved" else "") + key, text, seed))
    return out


def encode_prompt(tok, text):
    ids = tok.apply_chat_template([{"role": "user", "content": text}], **CHAT, return_dict=False)
    require(
        type(ids) is list and ids and all(type(v) is int and v >= 0 for v in ids),
        "Non-ID tokenizer output",
    )
    return ids


def good_length(model, ids):
    return len(ids) + MAX_NEW <= (4096 if model == "gemma" else LIMIT)


def request(tok, model, query, retry=None):
    key, txt, rng = query
    if retry is not None:
        txt = repair(retry)
    ids = encode_prompt(tok, txt)
    if not good_length(model, ids):
        if retry is not None:
            return None
        raise ValueError("Context limit exceeded. Truncation is forbidden.")
    return dict(key=key, ids=ids, seed=rng, sample=model == "qwen" and retry is None)


def again(record, writer):
    return record["answer"] is None and restore_layout(record["text"], writer) is None


def unpack(tok, model, q, ids):
    require(
        type(ids) is list
        and 1 <= len(ids) <= MAX_NEW
        and all(type(x) is int and x >= 0 for x in ids),
        "Invalid response tokens",
    )
    eos = ids[-1] in END[model]
    require(
        (len(ids) == MAX_NEW or eos) and not set(ids[:-1]).intersection(END[model]),
        "Truncated answer or generation after a stop token",
    )
    text = tok.decode(ids[:-1] if eos else ids, skip_special_tokens=False)
    return dict(
        output_ids=ids,
        input_hash=fingerprint(q["ids"]),
        input_tokens=len(q["ids"]),
        output_tokens=len(ids),
        text=text,
        eos=eos,
        answer=parse(text, model == "qwen"),
        sample=q["sample"],
        seed=q["seed"],
    )


def same_tokens(records):
    """Timing-free signature including every repair and the order of prompts."""
    return fingerprint(
        [
            [
                r["id"],
                [
                    [
                        k,
                        [
                            [a["input_hash"], a["seed"], a["output_ids"]]
                            for a in r["calls"][k]["attempts"]
                        ],
                    ]
                    for k in r["order"]
                ],
            ]
            for r in records
        ]
    )


def execute(rows, model, tok, backend):
    """Two waves with at most one greedy format-only retry where required."""
    result = []
    scheduled = []
    for r in rows:
        plans = queries(model, r)
        out = dict(id=r["id"], calls={}, order=[k for k, _, _ in plans])
        result.append(out)
        for plan in plans:
            attempts = []
            out["calls"][plan[0]] = {"attempts": attempts}
            scheduled.append((plan, request(tok, model, plan), attempts))
    writer = model == "qwen"
    waves = []
    for n in range(2):
        if not scheduled:
            break
        outputs, wave = backend.generate([q for _, q, _ in scheduled])
        require(wave["count"] == len(scheduled), "Mismatched wave size")
        waves.append(wave)
        more = []
        for (plan, q, attempts), (ids, timing) in zip(scheduled, outputs, strict=True):
            attempt = unpack(tok, model, q, ids)
            attempt.update(timing)
            attempts.append(attempt)
            if n == 0 and again(attempt, writer):
                q2 = request(tok, model, plan, attempt["text"])
                if q2 is not None:
                    more.append((plan, q2, attempts))
        scheduled = more
    for r in result:
        for call in r["calls"].values():
            call.update(delivery(call["attempts"], writer))
    return result, waves


def audit(rows, model, tok, data, waves):
    """Verify all prompt hashes and response decoding, including required retries."""
    n = [0, 0]
    writer = model == "qwen"
    for row, r in zip(rows, data, strict=True):
        require(r["id"] == row["id"] and set(r) == {"id", "calls", "order"}, "Row mismatch")
        expected = queries(model, row)
        require(
            r["order"] == [q[0] for q in expected]
            and set(r["calls"]) == set(r["order"])
            and len(expected) == len(r["calls"]),
            "Call mask or order",
        )
        for plan in expected:
            entry = r["calls"][plan[0]]
            a = entry["attempts"]
            require(1 <= len(a) <= 2, "Repair budget")
            seq = [request(tok, model, plan)]
            for j, at in enumerate(a):
                require(j < len(seq), "Unwarranted retry")
                expected_attempt = unpack(tok, model, seq[j], at["output_ids"])
                require({k: at[k] for k in expected_attempt} == expected_attempt, "Response drift")
                require(math.isfinite(at["seconds"]) and at["seconds"] > 0, "Invalid latency")
                require(0 <= at["cached"] <= at["input_tokens"], "Invalid cache accounting")
                n[j] += 1
                if j == 0 and again(expected_attempt, writer):
                    follow = request(tok, model, plan, expected_attempt["text"])
                    if follow is not None:
                        seq.append(follow)
            require(len(a) == len(seq), "Omitted retry")
            require(
                delivery(a, writer) == {k: entry[k] for k in ("delivered", "vote", "layout")},
                "Wrong delivered response",
            )
    require([x["count"] for x in waves] == [k for k in n if k], "Lost or duplicated executions")
    return n
