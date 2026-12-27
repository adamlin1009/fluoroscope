"""Commit the two writers' predecision scores *before* dispatching readers or perturbations."""

import math
import time
from collections import defaultdict

from binding import X, V, W, READERS, must
from common import lines, records, put, json_read, digest, now
from scheduling import population, entries, BANK
from acquire import folder
from slot_wire import fingerprint
from studies.review_value.predictor import predict, AXES
from studies.review_value.predictor.runtime import frozen

FORECAST = BANK / "forecasts"
PROOF = X / "predictions/forecasts.json"
SLOTS = ("w0", "w1", "w2")


def only_three(task, calls):
    """Independent of wire order. The learner receives exactly three permitted fields."""
    first = [calls[key] for key in SLOTS]
    votes = [call["vote"] for call in first]
    if None in votes:
        return None, None
    texts = [call["delivered"] for call in first]
    row = dict(task=task, drafts=votes, texts=texts)
    token_means = []
    for call in first:
        a = call["attempts"][0]
        must(a["sample"] and len(a["logp"]) == a["output_tokens"], "Sample log probabilities")
        lp = a["logp"][:-1] if a["eos"] else a["logp"]
        if not lp:
            return row, None
        token_means.append(math.fsum(lp) / len(lp))
    return row, math.fsum(token_means) / 3


def derived(writer):
    index = {r["id"]: r for r in population()[0]}
    for uid, calls in entries("evaluation", writer):
        case = index.pop(uid)
        learner, confidence = only_three(case["task"], calls)
        yield case["corpus"], uid, learner, confidence
    must(not index, "Incomplete forecast roster")


def application(rows, reverse=False):
    """Block costs include all features and all 28 scores. No cross-case learned statistics."""
    by_task = defaultdict(list)
    result = {}
    for task, uid, features, confidence in rows:
        must(uid not in result, "Duplicate score input")
        result[uid] = dict(
            id=uid, pred=None, confidence=confidence, feature_s=0.0, feature_wall_s=0.0
        )
        if features is not None:
            by_task[task].append((uid, features))
    n = 73 if reverse else 128
    for task in sorted(by_task):
        valid = by_task[task][::-1] if reverse else by_task[task]
        for start in range(0, len(valid), n):
            batch = valid[start : start + n]
            cpu, wall = time.process_time(), time.perf_counter()
            out = predict([r for _, r in batch])
            feature_s = (time.process_time() - cpu) / len(batch)
            feature_wall_s = (time.perf_counter() - wall) / len(batch)
            for (uid, _), p in zip(batch, out, strict=True):
                must(
                    set(p) == set(AXES) and all(map(math.isfinite, p.values())), "Prediction failed"
                )
                result[uid].update(pred=p, feature_s=feature_s, feature_wall_s=feature_wall_s)
    return result


def compare(records, other):
    fields = ("confidence", "pred", "id")
    must(
        set(records) == set(other)
        and all(all(a[k] == other[uid][k] for k in fields) for uid, a in records.items()),
        "Nondeterministic predecision features",
    )


FILES = ("runtime.py", "features.py", "coefficients.json", "projection.npz")


def load_verified(rows, expected):
    result = {}
    for r in rows:
        must(set(r) == {"id", "pred", "confidence", "feature_s", "feature_wall_s"}, "Score schema")
        uid = r["id"]
        must(uid in expected and uid not in result, "Duplicate or unknown score")
        t = [r["feature_s"], r["feature_wall_s"]]
        must(
            all(type(s) in (int, float) and math.isfinite(s) and s >= 0 for s in t),
            "Feature timing",
        )
        p, lf = r["pred"], r["confidence"]
        if p is None:
            must(lf is None and not any(t), "Invalid triple forecast")
        else:
            must(
                (lf is None or (type(lf) in (int, float) and math.isfinite(lf)))
                and set(p) == set(AXES)
                and all(type(x) in (float, int) and math.isfinite(x) for x in p.values())
                and all(t),
                "Forecast values",
            )
        result[uid] = r
    must(result.keys() == expected, "Missing scores")
    return result


def scored(writer):
    return load_verified(
        records(FORECAST / (writer + ".jsonl")), {r["id"] for r in population()[0]}
    )


def summary(writer, result):
    return dict(
        sha256=digest(FORECAST / (writer + ".jsonl")),
        records=len(result),
        valid=sum(r["pred"] is not None for r in result.values()),
        cpu_s=math.fsum(r["feature_s"] for r in result.values()),
        wall_s=math.fsum(r["feature_wall_s"] for r in result.values()),
        reordered_exact=True,
    )


def validate_doc(doc, spec):
    must(
        set(doc)
        == {"study", "created", "writer_receipts", "predictions", "axes", "slots", "frozen"}
        and doc["study"] == fingerprint(spec)
        and doc["axes"] == list(AXES)
        and doc["slots"] == list(SLOTS)
        and set(doc["frozen"]) == set(FILES)
        and set(doc["predictions"]) == set(W),
        "Forecast commitment mismatch",
    )


def writer_receipts():
    doc = {}
    for w in W:
        root = folder("evaluation", w)
        must(
            json_read(root / "reread.json")["verified"] == digest(root / "complete.json"),
            "No durable writer receipt",
        )
        doc[w] = {
            f: digest(root / (f + ".json")) for f in ("complete", "verified", "reread", "job")
        }
    return doc


def check():
    from commitment import verify

    doc = json_read(PROOF)
    validate_doc(doc, verify(online=False))
    must(doc["writer_receipts"] == writer_receipts(), "Changed writer predictions")
    for w in W:
        must(doc["predictions"][w] == summary(w, scored(w)), "Changed scores")
    for f, h in doc["frozen"].items():
        must(digest(V / "predictor" / f) == h, "Changed predictor")
    return doc


def run():
    from commitment import verify

    spec = verify()
    if PROOF.exists():
        return check()
    receipts = writer_receipts()
    for part, names in (("evaluation", READERS), ("probe", W)):
        for m in names:
            must(
                not (folder(part, m) / "job.json").exists(),
                "A downstream request predates this receipt",
            )
    frozen()
    summaries = {}
    for w in W:
        p = FORECAST / (w + ".jsonl")
        if not p.exists():
            result = application(derived(w))
            lines(p, [result[key] for key in sorted(result)])
        result = scored(w)
        compare(result, application(derived(w), reverse=True))
        summaries[w] = summary(w, result)
        print(w, summaries[w], flush=True)
    put(
        PROOF,
        dict(
            study=fingerprint(spec),
            created=now(),
            writer_receipts=receipts,
            predictions=summaries,
            axes=list(AXES),
            slots=list(SLOTS),
            frozen={f: digest(V / "predictor" / f) for f in FILES},
        ),
    )
    return check()


if __name__ == "__main__":
    run()
