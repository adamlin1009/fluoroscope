"""Symmetric pre-review features and layer diagnostics. No reference access."""

import hashlib
import re
from itertools import combinations

import numpy as np
from scipy.special import expit, xlogy

from . import worker as w
from .worker import require

DOMAIN = b"review-value/whitebox/730109/"
PAIRS = tuple(combinations(range(3), 2))
BUCKETS = 4096
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def components(cases, links):
    """Close links on the full development roster, before filtering by eligibility."""
    parent = {c["group"]: c["group"] for c in cases}
    require(len(parent) == len(cases), "Repeated development group")

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def merge(a, b):
        if a in parent and b in parent:
            lo, hi = sorted((root(a), root(b)))
            parent[hi] = lo

    for edge in links:
        merge(edge["left"], edge["right"])
    first = {}
    for c in cases:
        other = first.setdefault(c["prompt_digest"], c["group"])
        merge(c["group"], other)
    labels = [root(c["group"]) for c in cases]
    require(
        len(set(zip(labels, [c["corpus"] for c in cases], strict=True))) == len(set(labels)),
        "A linked source spans tasks. Revisit stratified resampling.",
    )
    return np.asarray(labels)


def development_train(groups):
    return np.asarray(
        [int(w.sha(DOMAIN + str(g).encode()), 16) * 5 < 3 * (1 << 256) for g in groups]
    )


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return [float(x.mean()), float(x.min()), float(x.max()), float(x.std())]


def words(s):
    return WORD.findall(s.casefold())


def overlap(x, y):
    a, b = set(x), set(y)
    return len(a & b) / max(1, len(a | b))


def lexical(case):
    """Bounded, deterministic text representation with separate feature namespaces."""
    marker = "\n\nClaim: " if case["corpus"] == "tabfact" else "\n\nQuestion: "
    source, sep, query = case["task"].rpartition(marker)
    require(sep and source and query, "Malformed rendered question")
    source, query = words(source), words(query)
    texts = sorted(case["texts"])
    reasons = [words("\n".join(t.strip().splitlines()[:-1])) for t in texts]
    distinct = len(set(texts))
    count = sum(case["votes"])
    split = int(count in (1, 2))
    majority = int(count >= 2)
    numeric = [
        case["corpus"] == "tabfact",
        majority,
        split,
        count,
        split * majority,
        len(source),
        len(query),
        case["prompt_tokens"],
        distinct,
        len(set(case["slots"])),
        overlap(source, query),
        len(set(source)) / max(1, len(source)),
    ]
    vectors = [
        [len(t) for t in texts],
        [len(reason) for reason in reasons],
        [len(set(r)) / max(1, len(r)) for r in reasons],
        [sum(v.isnumeric() for v in r) for r in reasons],
        [overlap(source, r) for r in reasons],
        [overlap(query, r) for r in reasons],
        [len(set(r) & set(source)) / max(1, len(set(r))) for r in reasons],
        [overlap(reasons[a], reasons[b]) for a, b in PAIRS],
        [len(set(reasons[a]) ^ set(reasons[b])) for a, b in PAIRS],
    ]
    for values in vectors:
        numeric.extend(stats(values))
    # Each prompt, query and draft gets a unit norm before pooling. Distinct
    # namespaces avoid treating the same word in task and reason as equivalent.
    hashed = np.zeros(BUCKETS, dtype=float)
    docs = [("s", source), ("q", query)] + [("d", words(t)) for t in texts]
    for role, tokens in docs:
        features = np.zeros(BUCKETS, dtype=float)
        for i in range(len(tokens)):
            for size in (1, 2):
                if i + size > len(tokens):
                    break
                key = (role + " " + " ".join(tokens[i : i + size])).encode()
                code = int.from_bytes(hashlib.blake2s(key, digest_size=4).digest(), "little")
                features[code % BUCKETS] += 1 if code >> 31 else -1
        scale = 1 / 3 if role == "d" else 1
        hashed += scale * features / max(np.linalg.norm(features), 1e-12)
    return numeric, hashed


def conflict(margin):
    return (margin.min(axis=1) < 0) & (margin.max(axis=1) > 0)


def confidence(scores, votes):
    """Full and two-choice scores measured at the actual next token."""
    no, yes, total, full_entropy, pmax = np.moveaxis(scores.astype(np.float64), -1, 0)
    diff = yes - no
    signed = diff * (2 * votes - 1)
    p = expit(diff)
    q = expit(-diff)
    binary_entropy = -xlogy(p, p) - xlogy(q, q)
    allowed = np.exp(np.logaddexp(no, yes) - total)
    selected = np.exp(np.where(votes == 1, yes, no) - total)
    require(np.all(allowed <= 1.0001) and np.all(selected <= 1.0001), "Invalid two-token mass")
    stats_by_slot = dict(
        no=no,
        yes=yes,
        margin=diff,
        absolute_margin=np.abs(diff),
        signed_margin=signed,
        p_yes=p,
        chosen_binary=expit(signed),
        chosen_probability=selected,
        allowed_mass=allowed,
        entropy=full_entropy,
        binary_entropy=binary_entropy,
        maximum=pmax,
    )
    x = np.stack(list(stats_by_slot.values()), axis=-1)
    disagreement = conflict(diff)
    against = signed < 0
    tied = diff == 0
    block = np.column_stack(
        (x.mean(1), x.min(1), x.max(1), x.std(1), disagreement, against.mean(1), tied.mean(1))
    )
    measures = {k: v.mean(axis=1) for k, v in stats_by_slot.items()}
    measures.update(
        opposed_slot_rate=against.mean(1),
        any_opposition=against.any(1),
        any_tie=tied.any(1),
        final_conflict=disagreement,
        margin_sd=diff.std(1),
        p_yes_sd=p.std(1),
    )
    return block, measures


def bf16(bits):
    require(bits.dtype == np.uint16, "Wrong storage type")
    return (bits.astype(np.uint32) << 16).view(np.float32)


def unit(bits):
    states = bf16(bits)
    scale = np.linalg.norm(states, axis=1, keepdims=True)
    require(np.all(np.isfinite(scale)) and np.all(scale > 0), "Invalid hidden state")
    return states / scale


def pooled(bits, slots):
    states = unit(bits)
    # Restore multiplicities by indexing the three original positions, even
    # when several continuations shared a pre-answer prefix.
    return sum(states[slots[:, j]].astype(np.float64) for j in range(3)) / 3


def pair_data(rows, slots, a):
    """Restore duplicate pairs and independently check both stored residual layers."""
    first, pairs = w.indices(rows)
    require(
        len(a["distance"]) == len(pairs) and len(a["prompt"]) == len(first),
        "Pair or prompt inventory mismatch",
    )
    group = np.cumsum(np.isin(np.arange(len(rows)), first)) - 1
    require(np.all(group[slots] == group[slots[:, 0], None]), "Slots cross prompts")
    pair_lookup = {k: i for i, k in enumerate(pairs)}
    d = a["distance"]
    out = np.zeros((len(slots), 3, *d.shape[1:]), dtype=np.float32)
    for j, (left, right) in enumerate(PAIRS):
        for i, row in enumerate(slots):
            lidx, ridx = sorted((row[left], row[right]))
            if lidx != ridx:
                out[i, j] = d[pair_lookup[lidx, ridx]]
    if pairs:
        # Recompute sparse cosine and RMS measurements in float64. This covers
        # every distinct pair at the two layers saved as complete vectors.
        for k, layer in enumerate((d.shape[1] // 2 - 1, d.shape[1] - 1)):
            raw = bf16(a["hidden"][:, k])
            for start in range(0, len(pairs), 128):
                left, right = np.asarray(pairs[start : start + 128]).T
                x, y = raw[left].astype(float), raw[right].astype(float)
                cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
                rms = np.sqrt(np.mean((x - y) ** 2, axis=1))
                expected = np.column_stack((1 - cos, rms))
                np.testing.assert_allclose(
                    d[start : start + 128, layer, 0], expected, rtol=2e-5, atol=1e-7
                )
    return out, group[slots[:, 0]]


def strata(votes, identical):
    unanimous = np.min(votes, axis=1) == np.max(votes, axis=1)
    require(np.all(~identical | unanimous), "Identical texts have different verdicts")
    return {
        "unanimous": unanimous,
        "all": np.ones(len(votes), dtype=bool),
        "split": ~unanimous,
        "varying_text": unanimous & ~identical,
        "identical_text": identical,
    }


def restore(rows, cases, arrays, links):
    """Construct one feature record per matched source. Never read results here."""
    all_groups = components(cases, links)
    active = np.asarray(["slots" in c for c in cases])
    keep = [c for c in cases if "slots" in c]
    groups = all_groups[active]
    corpora = np.asarray([c["corpus"] for c in keep])
    # Canonical slot order gives exact numerical invariance to permutations.
    order = [sorted(range(3), key=lambda j: (c["slots"][j], c["votes"][j])) for c in keep]
    slots = np.asarray([[c["slots"][j] for j in idx] for c, idx in zip(keep, order, strict=True)])
    votes = np.asarray([[c["votes"][j] for j in idx] for c, idx in zip(keep, order, strict=True)])
    require(set(slots.ravel()) == set(range(len(rows))), "Unused or out-of-range prefix")
    for case, i in zip(keep, slots[:, 0], strict=True):
        require(w.fingerprint(w.prompt(rows[i])) == case["prompt_digest"], "Prompt drift")
    pair, which = pair_data(rows, slots, arrays)
    mean_distance = pair.mean(1, dtype=np.float64)
    max_distance = pair.max(1)
    lens = arrays["lens"][slots].astype(float)
    varying = conflict(lens)
    tie = (lens == 0).any(axis=1)
    distinct = slots.max(1) != slots.min(1)
    require(not varying[~distinct].any() and not pair[~distinct].any(), "Duplicate prefix mismatch")
    scores = arrays["score"][slots]
    baseline, measure = confidence(scores, votes)
    require(np.array_equal(measure["final_conflict"], varying[:, -1]), "Answer lens mismatch")
    identical = np.asarray([len(set(c["texts"])) == 1 for c in keep])
    stats_by_layer = {
        "conflict": varying,
        "tie": tie,
        "margin_sd": lens.std(1),
        "mean_margin": lens.mean(1),
        "any_opposition": (lens * (2 * votes - 1)[:, :, None] < 0).any(1),
        "transition": np.column_stack(
            (np.zeros(len(keep), bool), (lens[:, :, 1:] * lens[:, :, :-1] < 0).any(1))
        ),
    }
    for site, name in enumerate(["1", "3", "5", "prompt"]):
        stats_by_layer["cosine_" + name] = 1 - mean_distance[:, :, site, 0]
        stats_by_layer["rms_" + name] = mean_distance[:, :, site, 1]
    measure.update(
        any_early_conflict=varying[:, :-1].any(1),
        same_prefix=~distinct,
        any_duplicate_prefix=np.asarray([len(set(x)) < 3 for x in slots]),
        any_duplicate_text=np.asarray([len(set(c["texts"])) < 3 for c in keep]),
    )
    # No logit-lens level features here. This is the variation-only comparison.
    geometry = np.column_stack(
        (
            mean_distance[:, :, :3].reshape(len(keep), -1),
            max_distance[:, :, :3].reshape(len(keep), -1),
            lens.std(1),
            np.ptp(lens, axis=1),
            varying,
        )
    )
    scalar, text = zip(*(lexical(c) for c in keep), strict=True)
    blocks = dict(
        scalar=np.asarray(scalar),
        text=np.asarray(text),
        confidence=baseline,
        midpoint=pooled(arrays["hidden"][:, 0], slots),
        final=pooled(arrays["hidden"][:, 1], slots),
        prompt=unit(arrays["prompt"])[which],
        geometry=geometry,
    )
    require(all(np.isfinite(x).all() for x in blocks.values()), "Invalid predictors")
    return dict(
        blocks=blocks,
        layers=stats_by_layer,
        measures=measure,
        train=development_train(groups),
        groups=groups,
        corpus=corpora,
        active=active,
        strata=strata(votes, identical),
    )
