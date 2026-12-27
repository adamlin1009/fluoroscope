"""DV1e. A strict last-word contrast using private first-attempt metadata and delivered bytes."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from studies.review_or_resample.analysis import PUBLIC, READERS, WRITERS
from .archive import OLD, check, load, sha
from .retrospective import averages, ratio, summary
from .text_match import deliveries

SEED = 731209
# A flag for possible explicit answer cues, not a claim to detect all implicit entailment.
CUE = re.compile(
    r"\b(?:yes|no|true|false|verdict|support(?:ed|s)?|contradict(?:ed|s)?|entail(?:ed|s)?|refute[ds]?|correct|incorrect)\b",
    re.I,
)
SCOPE = ("delivered", "writer_original", "both_original", "no_flag", "both_original_no_flag")
COLS = (
    "toward",
    "against",
    "signed",
    "one_issued",
    "any_missing",
    "both_correct",
    "both_wrong",
    "issued_flip",
    "right_correct",
    "wrong_correct",
    "right_defer",
    "wrong_defer",
    "blind_correct",
    "blind_defer",
    "right_vs_blind",
    "wrong_vs_blind",
    "balanced_vs_blind",
    "cue",
    "same_reason_response",
    "same_reason_flip",
)


def original(call):
    first = call["attempts"][0]
    return (
        len(call["attempts"]) == 1
        and call["layout"] is None
        and call["vote"] is not None
        and first["answer"] == call["vote"]
        and first["text"].strip() == call["delivered"]
    )


def pairs(calls):
    found = defaultdict(lambda: [[], []])
    for j in range(6):
        c = calls[f"w{j}"]
        if c["vote"] is None:
            continue
        text = c["delivered"]
        y = c["vote"]
        last = ("NO", "YES")[y]
        if text.endswith(last):
            prefix = text[: -len(last)]
            check(prefix[-1] in " \t:", "Non-terminal suffix")
            found[prefix][y].append((j, original(c)))
    return {key: pair for key, pair in found.items() if all(pair)}


def compare(y, blind, values, raw, writer_raw, flag, reasons):
    # values are raw votes in (advice NO, advice YES) order.
    a, b = values
    toward = int(a == 0 and b == 1)
    against = int(a == 1 and b == 0)
    right, wrong = values[y], values[1 - y]
    c = int(blind == y)
    rec = np.array(
        [
            toward,
            against,
            toward - against,
            values.count(None) == 1,
            None in values,
            a == b == y,
            a == b == 1 - y,
            toward + against,
            right == y,
            wrong == y,
            right is None,
            wrong is None,
            c,
            blind is None,
            int(right == y) - c,
            int(wrong == y) - c,
            (int(right == y) + int(wrong == y)) / 2 - c,
            flag,
            bool(reasons[0]) and reasons[0] == reasons[1],
            bool(reasons[0]) and reasons[0] == reasons[1] and bool(toward + against),
        ],
        float,
    )
    return rec, (True, writer_raw, raw, not flag, raw and not flag)


def observations(archive):
    index = {}

    def keep(m, uid, calls):
        if p := pairs(calls):
            index[m, uid] = p

    deliveries(archive, keep)
    import scheduling
    import acquire

    info = json.loads((OLD / "predictions/joint.json").read_bytes())
    _, routes = scheduling.population()
    rows = {}
    for reader in READERS:
        for part, expected in info["trace"]["evaluation_" + reader]["files"].items():
            check(
                sha(acquire.folder("evaluation", reader) / (part + ".json")) == expected,
                "Reader receipt drift",
            )
        for uid, calls in scheduling.entries("evaluation", reader):
            if uid not in archive.roster:
                continue
            mapping = {
                s: f"a{i}"
                for i, s in enumerate(scheduling.slots(archive.roster[uid], routes, reader))
            }
            for writer in WRITERS:
                if (writer, uid) not in index:
                    continue
                bucket = [[] for _ in SCOPE]
                for prefix, options in index[writer, uid].items():
                    responses = []
                    reasons = []
                    first = []
                    clean = []
                    for slots in options:
                        matches = [calls[mapping[(writer, i)]] for i, _ in slots]
                        check(
                            len({m["vote"] for m in matches}) == 1, "Identical prompts changed vote"
                        )
                        check(
                            len({m["attempts"][0]["input_hash"] for m in matches}) == 1,
                            "Repeat input changed",
                        )
                        responses.append(matches[0]["vote"])
                        texts = {m["delivered"] for m in matches}
                        check(len(texts) == 1, "Repeat text changed")
                        text = matches[0]["delivered"]
                        reasons.append("\n".join(text.splitlines()[:-1]) if text else "")
                        first.append(any(w for _, w in slots))
                        clean.append(
                            any(w and original(m) for (_, w), m in zip(slots, matches, strict=True))
                        )
                    cue = bool(CUE.search("\n".join(prefix.splitlines()[:-1])))
                    v, included = compare(
                        archive.truth[uid],
                        calls["blind"]["vote"],
                        responses,
                        all(clean),
                        all(first),
                        cue,
                        reasons,
                    )
                    for dest, use in zip(bucket, included, strict=True):
                        if use:
                            dest.append(v)
                for scope, group in zip(SCOPE, bucket, strict=True):
                    if group:
                        rows[uid, writer, reader, scope] = np.r_[1, len(group), np.mean(group, 0)]
    return rows


def report(archive, rows, draws=10000):
    rng = np.random.default_rng(SEED)
    bank = []
    for task in PUBLIC:
        ids = archive.ids[task]
        g = np.array([archive.clusters[archive.roster[i]["group"]] for i in ids])
        shape = (len(ids), len(WRITERS), len(READERS), len(SCOPE), len(COLS) + 2)
        arr = np.zeros(shape)
        for n, uid in enumerate(ids):
            for i, w in enumerate(WRITERS):
                for j, r in enumerate(READERS):
                    for k, scope in enumerate(SCOPE):
                        if (uid, w, r, scope) in rows:
                            arr[n, i, j, k] = rows[uid, w, r, scope]
        z = averages(arr.reshape(len(ids), -1), g, rng, draws).reshape((draws + 1, *shape[1:]))
        bank.append((task, z, arr, g))

    def extract(t, wi, ri, scope):
        which = [
            b
            for b in bank
            if t in (b[0], "all")
            or (t == "without_rules" and b[0] != "ruletaker")
            or (t == "tabfact_boolq" and b[0] in ("tabfact", "boolq"))
        ]

        def take(a):
            return a[:, wi, ri, scope].reshape((len(a), -1, a.shape[-1]))

        x = np.mean([take(z).mean(1) for _, z, _, _ in which], axis=0)
        groups = sum(len(set(g[take(arr)[:, :, 0].sum(1) > 0])) for _, _, arr, g in which)
        pairs = sum(int(take(arr)[:, :, 1].sum()) for _, _, arr, _ in which)
        if groups >= 20:
            for i, k in enumerate(("support", *COLS)):
                val = x[:, 0] if i == 0 else ratio(x[:, i + 1], x[:, 0])
                yield [
                    t,
                    WRITERS[wi] if type(wi) is int else "all",
                    READERS[ri] if type(ri) is int else "all",
                    SCOPE[scope],
                    groups,
                    pairs,
                    k,
                    *summary(val),
                ]

    all_ = slice(None)
    for s in range(len(SCOPE)):
        yield from extract("all", all_, all_, s)
        for i in range(len(WRITERS)):
            yield from extract("all", i, all_, s)
        for j in range(len(READERS)):
            yield from extract("all", all_, j, s)
        for task in (*PUBLIC, "without_rules", "tabfact_boolq"):
            yield from extract(task, all_, all_, s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    source = load()
    out = list(report(source, observations(source)))
    with args.output.open("x", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [
                [
                    "task",
                    "writer",
                    "reader",
                    "scope",
                    "groups",
                    "reader_prefixes",
                    "measure",
                    "point",
                    "lower",
                    "upper",
                    "undefined",
                ],
                *out,
            ]
        )
