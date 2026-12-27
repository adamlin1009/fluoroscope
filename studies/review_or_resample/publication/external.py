"""Run the two decision comparisons on a new binary task and one writer.

This companion tool is separate from the locked full estimators. It has no
network or model calls. The first command needs only tasks and three drafts.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from studies.review_value.evaluation.ranking import Rank
from studies.review_value.evaluation.schema import RATES, SEED
from studies.review_value.predictor import predict

FIELDS = ("correct", "wrong", "deferred")
MEASURES = (
    *FIELDS,
    "corrected",
    "spoiled",
    "lost_to_deferral",
    "unanimous_corrected",
    "unanimous_spoiled",
    "unanimous_lost",
    "reviewed",
)
START = (0, 1, 2)


def require(test, message):
    if not test:
        raise ValueError(message)


def pairs(fields):
    out = dict(fields)
    require(len(fields) == len(out), "Duplicate JSON key")
    return out


def read(path, digest=None):
    raw = path.read_bytes()
    if digest is not None:
        require(hashlib.sha256(raw).hexdigest() == digest, "Different file from commitment")
    return [json.loads(r.decode("utf-8"), object_pairs_hook=pairs) for r in raw.splitlines()]


def index(rows, expected):
    out = {}
    for row in rows:
        require(type(row) is dict and set(row) == {"id", *expected}, "Unexpected columns")
        key = row["id"]
        require(type(key) is str and key.strip() and key not in out, "Empty or repeated ID")
        out[key] = row
    require(out, "Empty input")
    return dict(sorted(out.items()))


def bit(x):
    return type(x) is int and x in (0, 1)


def votes(vals, size):
    require(
        type(vals) is list and len(vals) == size and all(v is None or bit(v) for v in vals),
        "Expected binary votes or null",
    )


def group(s):
    require(type(s) is str and s.strip(), "Provide a source group")


def plan(starts):
    """Reject extra fields, including labels or additional responses."""
    inputs = index(starts, {"group", "task", "texts", "drafts"})
    scored = []
    pending = []
    for row in inputs.values():
        votes(row["drafts"], 3)
        group(row["group"])
        require(type(row["task"]) is str and row["task"].strip(), "Missing task")
        text = row["texts"]
        require(type(text) is list and len(text) == 3, "Three texts required")
        for v, t in zip(row["drafts"], text, strict=True):
            require(
                t is None if v is None else type(t) is str and t.strip(), "Text and vote mismatch"
            )
        if None not in row["drafts"]:
            pending.append({k: row[k] for k in ("task", "texts", "drafts")})
        scored.append({k: row[k] for k in ("id", "group", "drafts")})
    forecast = iter(predict(pending))
    for row in scored:
        scores = next(forecast) if None not in row["drafts"] else None
        row.update({k: scores[k] if scores is not None else None for k in ("risk", "value")})
    return scored


def decode(rows, results, references):
    starts = index(rows, {"group", "drafts", "risk", "value"})
    reads = index(results, {"additional", "reads"})
    labels = index(references, {"label"})
    require(starts.keys() == reads.keys() == labels.keys(), "ID sets differ")
    sizes = set()
    for uid, original in starts.items():
        group(original["group"])
        w = original["drafts"]
        votes(w, 3)
        for key, lower in (("risk", 0), ("value", -1)):
            f = original[key]
            require(
                f is None if None in w else type(f) in (float, int) and lower <= f <= 1,
                "Invalid forecast",
            )
        item = reads[uid]
        more = item["additional"]
        require(type(more) is list and len(more) in (0, 3), "Zero or three extra slots required")
        votes(more, len(more))
        bank = w + more
        sizes.add(len(bank))
        require(type(item["reads"]) is list and len(item["reads"]) == 3, "Three readers required")
        for line in item["reads"]:
            votes(line, len(bank))
            require(
                all(b is not None or r is None for b, r in zip(bank, line, strict=True)),
                "Cannot review a missing draft",
            )
        require(bit(labels[uid]["label"]), "Binary references required")
    require(len(sizes) == 1, "Use the same bank size for each input")
    return starts, reads, labels


def code(bank, y):
    return [(-1 if x is None else int(x == y)) for x in bank]


def vote(a):
    """Rows are coded 1 correct, 0 incorrect and −1 missing."""
    present = (a >= 0).all(axis=-1)
    lead = 2 * a.sum(axis=-1) - a.shape[-1]
    correct = np.where(present, (lead > 0) + 0.5 * (lead == 0), 0.0)
    return np.stack((correct, present - correct, ~present), axis=-1)


def integrate(w, r):
    """Enumerate one common set of reader permutations per starting triple."""
    totals = {}
    complete = np.all(w[:, :3] >= 0, axis=1)
    majority = vote(w[:, :3])
    six = vote(w)
    for slots in itertools.combinations(range(w.shape[1]), 3):
        x = w[:, slots]
        v = vote(x)
        t = (v[:, 2] == 0) & (x.min(axis=1) != x.max(axis=1))
        review = sum(vote(r[:, np.arange(3), list(p)]) for p in itertools.permutations(slots)) / 6
        if slots == START:
            first = review
            split = t
        if w.shape[1] == 6:
            for name, a in (("review", review), ("sample6", six)):
                totals[name] = totals.get(name, 0) + np.where(t[:, None], a, v) / 20
    changes = (first - majority) * complete[:, None]
    events = np.c_[majority[:, 1] * first[:, 0], majority[:, 0:1] * first[:, 1:]]
    np.testing.assert_allclose(changes[:, 0], events[:, 0] - events[:, 1:].sum(1), atol=1e-12)
    return (
        totals,
        majority,
        complete,
        split,
        np.c_[changes, events, events * (complete & ~split)[:, None], complete],
    )


def estimate(rows, results, references, reps=10000, seed=SEED):
    """One new task. Each input has unit weight and clustered siblings move together."""
    require(type(reps) is int and reps >= 1, "Positive replicate count required")
    starts, reads, labels = decode(rows, results, references)
    w, r = [], []
    for key, rec in starts.items():
        y = labels[key]["label"]
        w.append(code(rec["drafts"] + reads[key]["additional"], y))
        r.append([code(v, y) for v in reads[key]["reads"]])
    groups, inv = np.unique(
        np.asarray([a["group"] for a in starts.values()], dtype=object), return_inverse=True
    )
    n = len(groups)
    totals, base, valid, split, gains = integrate(np.array(w), np.array(r))
    scores = {k: np.array([x[k] for x in starts.values()], dtype=float) for k in ("value", "risk")}
    scores.update(split_first=split.astype(float), random=np.zeros(len(valid)))
    policies = {k: Rank(s, valid) for k, s in scores.items()}

    def counts(arr, fields):
        return dict(zip(fields, (1000 * arr.mean(axis=0)).tolist(), strict=True))

    rates = {str(q): {} for q in RATES}
    pieces = {k: [] for k in policies}
    paired = []
    rng = np.random.default_rng(seed)
    # The first row is the empirical population. Other rows resample sources.
    for i in range(0, reps, 128):
        freq = rng.multinomial(n, np.full(n, 1 / n), size=min(128, reps - i))[:, inv]
        if i == 0:
            freq = np.vstack([np.ones(len(valid), int), freq])
        size = freq.sum(1)
        if totals:
            delta = totals["review"][:, 0] - totals["sample6"][:, 0]
            paired.append(100 * (freq @ delta) / size)
        for k, p in policies.items():
            select = p.bind(freq)
            pieces[k].append(100 * select.total(gains[:, 0]) / size[:, None])
            if i == 0:
                for j, q in enumerate(RATES):
                    prob = select.weights(j)[0]
                    np.testing.assert_allclose(prob.sum(), valid.sum() * q / 100, atol=1e-10)
                    values = prob[:, None] * gains
                    values[:, :3] += base
                    rates[str(q)][k] = counts(values, MEASURES)

    def ci(x):
        return [float(x[0]), *np.quantile(x[1:], [0.025, 0.975]).tolist()]

    changes = {k: np.concatenate(v) for k, v in pieces.items()}
    for j, q in enumerate(RATES):
        row = rates[str(q)]
        for k, x in changes.items():
            row[k]["gain_pp"] = ci(x[:, j])
        row["value_minus_risk_pp"] = ci((changes["value"] - changes["risk"])[:, j])
    out = dict(
        inputs=len(starts),
        source_groups=n,
        valid=int(valid.sum()),
        split=int(split.sum()),
        seed=seed,
        replicates=reps,
        first_three_per_1000=counts(base, FIELDS),
        route_per_1000=rates,
        interpretation="One task and writer. Brackets are pointwise source resamples conditional on the bank. An interval cannot diagnose a change in tasks or refitting. Tiny or discrete samples can give misleading coverage.",
    )
    if totals:
        out["all_starts_per_1000"] = {k: counts(a, FIELDS) for k, a in totals.items()}
        out["review_minus_sample6_pp"] = ci(np.concatenate(paired))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    pre = sub.add_parser("plan")
    pre.add_argument("starts", type=Path)
    pre.add_argument("scores", type=Path)
    post = sub.add_parser("assess")
    post.add_argument("scores", type=Path)
    post.add_argument("observations", type=Path)
    post.add_argument("references", type=Path)
    post.add_argument("--scores-hash", required=True)
    post.add_argument("--observations-hash", required=True)
    post.add_argument("--reps", type=int, default=10000)
    args = parser.parse_args()
    if args.stage == "plan":
        scored = plan(read(args.starts))
        payload = "".join(
            json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in scored
        ).encode()
        with args.scores.open("xb") as f:
            f.write(payload)
        print(hashlib.sha256(payload).hexdigest())
    else:
        scores = read(args.scores, args.scores_hash)
        observations = read(args.observations, args.observations_hash)
        print(
            json.dumps(
                estimate(scores, observations, read(args.references), args.reps),
                indent=2,
                allow_nan=False,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
