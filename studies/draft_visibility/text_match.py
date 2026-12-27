"""DV1d. Compare the exact delivered advice from closed writer blocks. Aggregate only."""

import argparse
import json
import re
import sys
import unicodedata
from itertools import combinations, permutations, product
from math import comb
from pathlib import Path

import numpy as np

from studies.review_or_resample.analysis import PUBLIC, WRITERS

from .archive import OLD, check, coded, load, sha
from .retrospective import averages, ratio, summary

SEED = 731208
FIELDS = ("exact", "near", "other")
TERMINAL = re.compile(r"(?i)\b(yes|no)\b")


def classify(a, b):
    """Only the terminal YES/NO bytes may differ in the exact class."""

    def split(text):
        reason, _, line = text.rpartition("\n")
        check(reason and len(TERMINAL.findall(line)) == 1, "Ambiguous terminal boundary")
        return TERMINAL.sub("_", text[len(reason) :]), reason

    t, u = split(a)
    v, w = split(b)
    if u == w and t == v:
        return "exact"

    def bag(x):
        return set(re.findall(r"\w+", unicodedata.normalize("NFKC", x).casefold()))

    x, y = bag(u), bag(w)
    matched = 5 * len(x & y) >= 4 * len(x | y) and 10 * min(len(u), len(w)) >= 9 * max(
        len(u), len(w)
    )
    return "near" if matched else "other"


def deliveries(archive, audit_writer=None):
    """Reuse the release's own offline block validator in a dedicated Python process."""
    check("binding" not in sys.modules and "prompts" not in sys.modules, "Run in a fresh process")
    sys.path.insert(0, str(OLD / "engine"))
    import binding
    import scheduling
    import acquire

    check(binding.X == OLD, "Wrong engine")
    manifest = json.loads((OLD / "predictions/joint.json").read_bytes())
    data = {}
    for model in WRITERS:
        info = manifest["trace"]["evaluation_" + model]
        for part, value in info["files"].items():
            check(
                sha(acquire.folder("evaluation", model) / (part + ".json")) == value,
                "Writer receipt drift",
            )
        for uid, calls in scheduling.entries("evaluation", model):
            if uid not in archive.roster:
                continue
            if audit_writer is not None:
                audit_writer(model, uid, calls)
            data[model, uid] = [
                (calls[f"w{i}"]["vote"], calls[f"w{i}"]["delivered"]) for i in range(6)
            ]
    check(len(data) == len(archive.roster) * 2, "Missing delivery")
    return data


def inspect_case(w, r, drafts):
    low, high = ([i for i, v in enumerate(w) if v == label] for label in (0, 1))
    duplicates = changed = 0
    for s in (low, high):
        for a, b in combinations(s, 2):
            if drafts[a] == drafts[b]:
                duplicates += 3
                changed += int((r[:, a] != r[:, b]).sum())
    out = np.zeros((len(FIELDS), 3))
    if min(len(low), len(high)) < 2:
        return out, duplicates, changed
    splits = len(low) * comb(len(high), 2) + len(high) * comb(len(low), 2)
    for x, y in product(low, high):
        category = FIELDS.index(classify(drafts[x], drafts[y]))
        for a, b in product(set(low) - {x}, set(high) - {y}):
            for focus, i, j in permutations(range(3)):
                changed_vote = 0
                if {r[i, a], r[j, b]} == {0, 1} and r[focus, x] < 2 and r[focus, y] < 2:
                    changed_vote = int(r[focus, y]) - int(r[focus, x])
                out[category] += (1, changed_vote, abs(changed_vote))
    return out * (splits / (20 * out[:, 0].sum())), duplicates, changed


def run(archive, records):
    rng = np.random.default_rng(SEED)
    pooled = []
    duplicates = changed = 0
    cases = {k: set() for k in FIELDS}
    for task in PUBLIC:
        data = archive.tables[task]
        clusters = [archive.clusters[g] for g in data.groups[data.group_index]]
        counts = np.zeros((len(clusters), len(FIELDS), 3))
        for model in WRITERS:
            w, r, _ = coded(data.writers[model])
            for i, uid in enumerate(archive.ids[task]):
                drafts = records[model, uid]
                check(
                    [2 if v is None else int(v == archive.truth[uid]) for v, _ in drafts]
                    == w[i].tolist(),
                    "Writer slot drift",
                )
                comp, m, n = inspect_case(w[i], r[i], [t for _, t in drafts])
                counts[i] += comp / len(WRITERS)
                duplicates += m
                changed += n
                for j, k in enumerate(FIELDS):
                    if comp[j, 0]:
                        cases[k].add((task, clusters[i]))
        pooled.append(
            averages(counts.reshape(len(counts), -1), clusters, rng, 10_000).reshape(
                -1, len(FIELDS), 3
            )
        )
    total = np.mean(pooled, 0)
    full = total.sum(1)
    # Reproduce DV1c by an intentionally different enumeration.
    check(abs(full[0, 1] / full[0, 0] - 0.250424408790) < 1e-11, "DV1c mismatch")
    strata = {}
    for j, k in enumerate(FIELDS):
        n = len(cases[k])
        a = total[:, j]
        stats = dict(groups=n, share=summary(ratio(a[:, 0], full[:, 0])))
        if n >= 20:
            stats.update(
                signed=summary(ratio(a[:, 1], a[:, 0])),
                issued_switch=summary(ratio(a[:, 2], a[:, 0])),
            )
        strata[k] = stats
    return dict(
        seed=SEED,
        draws=10_000,
        identical_input_reader_pairs=duplicates,
        different_final_categories=changed,
        strata=strata,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    source = load()
    result = run(source, deliveries(source))
    with args.output.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
