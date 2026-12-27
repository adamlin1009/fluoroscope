"""Pilot-only input and ballot projections. Never open reference labels here."""

from common import (
    BASE,
    HERE,
    MODELS,
    READERS,
    TASKS,
    N,
    digest,
    json_read,
    put,
    rank,
    records,
    seed,
    sha,
)
from formatting import delivery
from prompts import content, order, parse, repair, request_order

VERSION = "v2"
COHORT = "pilot-1"
ROOT = BASE / "runs" / VERSION
PUBLIC = HERE / "results" / VERSION
SEAL = HERE / "frozen" / (VERSION + ".json")


def inputs():
    specs = json_read(HERE / "intake.json")["splits"]
    out = {}
    for task in TASKS:
        name = f"{COHORT}/{task}.jsonl"
        path = BASE / "inputs" / name
        if digest(path) != specs[name]["inputs_sha256"]:
            raise ValueError("Input changed")
        listed = list(records(HERE / "rosters" / name))
        positions = list(records(path))
        if len(positions) != N:
            raise ValueError("Pilot size mismatch")
        for i, (r, ok) in enumerate(zip(positions, listed, strict=True)):
            if (
                set(r) != {"id", "group", "task", "task_sha256", "uri"}
                or ok != {k: r[k] for k in ["id", "group", "task_sha256"]}
                or sha(r["task"]) != r["task_sha256"]
            ):
                raise ValueError("Presentation roster mismatch")
            out[task, i] = r
    return out


def queue(model, lo, hi):
    # Randomize which task leads each rank, with exactly one of each source type.
    if lo < 0 or hi > N:
        raise ValueError("Only the pilot is runnable")
    for i in range(lo, hi):
        for t in sorted(TASKS, key=lambda task: rank("order", model, i, task)):
            yield t, i


def output(role, t, i, repeat=False):
    if t not in TASKS or not 0 <= i < N or role not in (*MODELS, "pooled"):
        raise ValueError("Outside pilot")
    return ROOT / ("repeat" if repeat else "predictions") / role / t / f"{i:03}.json"


def draft_records(t, i):
    answers = readout("qwen", t, i)["calls"]
    return [answers[f"w{j}"] for j in range(3)]


def make_requests(row, model, role, drafts=None):
    """The ID only controls call order and RNG. Contents receive the stimulus alone."""
    uid = row["id"]
    task = row["task"]
    if role == "qwen":
        if model != role or drafts is not None:
            raise ValueError("An isolated writer required")
        return [(f"w{j}", content(task, writer=True), seed("draw", uid, j)) for j in range(3)]
    if model not in READERS or role not in (model, "pooled") or len(drafts) != 3:
        raise ValueError("Reader needs exactly three recorded slots")
    texts = [r["delivered"] for r in drafts]
    if role == "pooled":
        if any(x is None for x in texts):
            return []
        return [
            (
                "pooled",
                content(task, advice=[texts[j] for j in order(uid)]),
                seed("pool", uid, model),
            )
        ]
    advice = {"blind": (), "yes": ("VERDICT YES",), "no": ("VERDICT NO",)}
    advice.update({f"d{j}": (text,) for j, text in enumerate(texts) if text is not None})
    return [
        (k, content(task, advice=advice[k]), seed("reader", uid, model, k))
        for k in request_order(uid, model)
        if k in advice
    ]


def signed_write(path, data):
    from common import encode

    put(path, {"data": data, "checksum": sha(encode(data))})


def readout(role, t, i, repeat=False):
    from common import encode

    obj = json_read(output(role, t, i, repeat))
    if obj["checksum"] != sha(encode(obj["data"])):
        raise ValueError("Raw record modified")
    row = obj["data"]
    if row["freeze"] != digest(SEAL) or row["role"] != role:
        raise ValueError("Wrong stage seal")
    return row


def verify_call(result, req, writer):
    if result["request_order"] != [r[0] for r in req] or set(result["calls"]) != {
        r[0] for r in req
    }:
        raise ValueError("Missing or duplicate calls")
    for key, msg, rng in req:
        v = result["calls"][key]
        a = v["attempts"]
        if len(a) not in (1, 2):
            raise ValueError("Too many attempts")
        for j, attempt in enumerate(a):
            if j:
                if a[0]["answer"] is not None:
                    raise ValueError("Unnecessary repair")
                msg = repair(a[0]["text"])
            if (
                attempt["seed"] != rng
                or attempt["message"] != msg
                or attempt["sample"] != (writer and j == 0)
            ):
                raise ValueError("Changed input or sampling")
            if (
                attempt["answer"] != parse(attempt["text"], writer)
                or not 0 < attempt["output_tokens"] <= 80
            ):
                raise ValueError("Unexpected verdict or response length")
        if delivery(a, writer) != {k: v.get(k) for k in ("vote", "layout", "delivered")}:
            raise ValueError("Incorrect delivery")
    return True


def grid(t, i):
    """The only data permitted for planning are the IDs and these nine cells."""
    rows = [readout(name, t, i) for name in READERS]
    if len({r["id"] for r in rows}) != 1:
        raise ValueError("Reader mismatch")
    return [[r["calls"].get(f"d{j}", {}).get("vote") for j in range(3)] for r in rows]


def projected(t, i, row):
    return {"id": row["id"], "group": row["group"], "votes": grid(t, i)}


def blind_votes(t, i):
    return [readout(name, t, i)["calls"]["blind"]["vote"] for name in READERS]
