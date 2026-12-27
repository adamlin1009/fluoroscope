"""Permutation-invariant quantities available before paying for review.

There are no fitted vocabularies. The only learned text parameters are document
frequencies and a low-rank projection in a fixed hashed space.
"""

import hashlib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

SEED = 730109
WIDTH = 2048
RANK = 32
PAIRS = ((0, 1), (0, 2), (1, 2))
WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)
MARK = re.compile(
    r"(?im)^\s*(?:claim|question|hypothesis|statement|assertion|query|proposition):[ \t]*"
)
END = re.compile(r"(?i)\bverdict(?:\s*:\s*|\s+)(?:yes|no)[.!]?\s*\Z")
STOP = set(
    "a an to and the is of for it by on at in its are that this was as has with from there "
    "or have about be been were than whom who when what how claim statement passage table "
    "source evidence given question premise hypothesis answer article says states".split()
)
NEGATIVE = set(
    "not no never none neither nor without absent false incorrect wrong lacks cannot "
    "unsupported contradicts contradict contrary untrue impossible denies refutes".split()
)
HEDGE = set(
    "might may maybe likely possibly probably appears seems suggests seem "
    "unclear ambiguous uncertain unknown insufficient perhaps implied implies assume "
    "cannot unspecified inconclusive outside infer inferred sure explicit explicitly".split()
)
SUPPORT = set(
    "supports supported confirms proves matches consistent entails entailed "
    "correct true yes accurate agrees verifies indeed".split()
)
EXTREME = set(
    "only all any every always never least most highest lowest fewer more less before after "
    "exactly first last maximum minimum smallest largest best worst total combined both".split()
)
OPPOSITES = (
    ("first", "last"),
    ("most", "least"),
    ("more", "less"),
    ("more", "fewer"),
    ("higher", "lower"),
    ("highest", "lowest"),
    ("before", "after"),
    ("largest", "smallest"),
    ("same", "different"),
    ("true", "false"),
    ("correct", "incorrect"),
    ("supports", "contradicts"),
    ("won", "lost"),
    ("yes", "no"),
    ("all", "none"),
)


def parts(task):
    """Read the final question marker. Keep an unrecognized task as one source."""
    last = None
    for match in MARK.finditer(task):
        last = match
    if last is None:
        return task, ""
    prefix = task[: last.start()].strip()
    # Remove the fixed instruction paragraph, where present.
    source = prefix.split("\n\n", 1)[-1]
    return source.strip(), task[last.end() :].strip()


def reason(text):
    lines = text.strip().splitlines()
    if len(lines) > 1 and END.fullmatch(lines[-1].replace("**", "").strip()):
        lines.pop()
    return " ".join(" ".join(lines).split())


def words(text):
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold().replace("’", "'"))


def content(seq):
    return set(seq) - STOP


def numbers(seq):
    return {w for w in seq if w[0].isdecimal()}


def negative(seq):
    return bool(NEGATIVE.intersection(seq) or any(w.endswith("n't") for w in seq))


def jaccard_distance(a, b):
    return len(a ^ b) / max(1, len(a | b))


def coverage(needles, evidence):
    return len(needles & evidence) / max(1, len(needles))


def ngrams(seq, n):
    return {tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)}


def contradiction(a, b):
    return any((u in a and v in b) or (v in a and u in b) for u, v in OPPOSITES) or (
        negative(a) != negative(b) and bool(content(a) & content(b))
    )


def average(x):
    return sum(x) / len(x)


def validate(row):
    if type(row) is not dict or set(row) != {"task", "texts", "drafts"}:
        raise ValueError("Only task, texts and drafts can be scored")
    task, texts, votes = row["task"], row["texts"], row["drafts"]
    if not (
        type(task) is str
        and task.strip()
        and isinstance(texts, (tuple, list))
        and isinstance(votes, (tuple, list))
        and len(texts) == len(votes) == 3
        and all(type(t) is str and t.strip() for t in texts)
        and all(type(v) is int and v in (0, 1) for v in votes)
    ):
        raise ValueError("Expected a rendered question and a valid triple")
    pairs = sorted(zip(texts, votes, strict=True))
    return task, [text for text, _ in pairs], [v for _, v in pairs]


def describe(row):
    task, texts, votes = validate(row)
    source, query = parts(task)
    reasons = list(map(reason, texts))
    seq = list(map(words, reasons))
    vocab = list(map(set, seq))
    informative = list(map(content, seq))
    figures = list(map(numbers, seq))
    s, q = words(source), words(query)
    sc, qc = content(s), content(q)
    sn, qn = numbers(s), numbers(q)
    sb = ngrams(s, 2)
    source_index = {t: i for i, t in reversed(list(enumerate(s)))}
    majority = int(sum(votes) >= 2)
    split = int(len(set(votes)) > 1)
    # The dot prefix encodes dependencies. v = verdict, q = task alone,
    # r = reason, g = grounding in task, s = learned semantic projection.
    features = {
        "v.split": split,
        "v.majority_yes": majority,
        "v.split_yes": split * majority,
        "q.source_length": math.log1p(len(s)),
        "q.lines": math.log1p(len(source.splitlines())),
        "q.delimiters": math.log1p(sum(source.count(c) for c in "#|\t")),
        "q.query_length": math.log1p(len(q)),
        "q.source_numeric": len(sn) / max(1, len(sc)),
        "q.source_diversity": len(set(s)) / max(1, len(s)),
        "q.query_negation": negative(q),
        "q.query_quantity": math.log1p(len(qn)),
        "q.query_extreme": bool(qc & EXTREME),
        "q.query_grounding": coverage(qc, sc),
        "q.query_missing_number": bool(qn - sn),
        "q.query_bigram": coverage(ngrams(q, 2), sb),
        "q.source_negative": sum(w in NEGATIVE for w in s) / max(1, len(s)),
        "r.unique": len(set(reasons)),
        "r.identical": len(set(reasons)) == 1,
    }
    minority = [i for i, v in enumerate(votes) if v != majority]

    def summarize(name, values, *, spread=True, gap=False):
        features[name + "_mean"] = average(values)
        if spread:
            features[name + "_range"] = max(values) - min(values)
        if gap:
            features["v" + name + "_minority_gap"] = (
                1.5 * (values[minority[0]] - average(values)) if minority else 0.0
            )

    summarize("r.words", [len(a) for a in seq], gap=True)
    summarize("r.chars", [len(a) for a in reasons])
    summarize("r.diversity", [len(set(a)) / max(len(a), 1) for a in seq])
    summarize("r.quantities", list(map(len, figures)), gap=True)
    summarize("r.hedged", [bool(a & HEDGE) for a in vocab], gap=True)
    summarize("r.support", [bool(a & SUPPORT) for a in vocab], gap=True)
    summarize("r.negated", list(map(negative, vocab)), gap=True)
    summarize("r.extreme", [bool(a & EXTREME) for a in vocab])
    summarize("r.punctuation", [sum(c in "?!:;()" for c in a) for a in reasons])
    summarize("r.quoted", [bool(set(a) & set('“”"')) for a in reasons], spread=False)
    summarize(
        "vr.incongruent",
        [
            int((v and negative(a)) or (not v and bool(a & SUPPORT) and not negative(a)))
            for a, v in zip(vocab, votes, strict=True)
        ],
    )
    summarize("g.source", [coverage(a, sc) for a in informative], gap=True)
    summarize("g.query", [coverage(a, qc) for a in informative], gap=True)
    summarize("g.query_recall", [coverage(qc, a) for a in informative], gap=True)
    summarize("g.query_opposed", [contradiction(a, qc) for a in vocab], gap=True)
    summarize("g.novel_quantity", [bool(a - sn) for a in figures], gap=True)
    summarize("g.query_quantity", [coverage(qn, a) for a in figures])
    summarize("g.source_bigram", [coverage(ngrams(a, 2), sb) for a in seq], gap=True)
    summarize(
        "g.position",
        [
            average([source_index[w] / max(len(s), 1) for w in sorted(a & sc)] or [0])
            for a in informative
        ],
    )
    pairs = [
        ("r.lexical", vocab),
        ("r.bigram", [ngrams(a, 2) for a in seq]),
        ("r.trigram", [ngrams(" ".join(a), 3) for a in seq]),
        ("r.numbers", figures),
        ("g.shared_citations", [a & sc for a in informative]),
    ]
    for name, sets in pairs:
        d = [jaccard_distance(sets[i], sets[j]) for i, j in PAIRS]
        summarize(name, d)
        if name == "r.lexical":
            features["vr.majority_distance"] = (
                next(x for x, (i, j) in zip(d, PAIRS, strict=True) if votes[i] == votes[j])
                if split
                else 0
            )
    summarize("r.conflict", [contradiction(vocab[i], vocab[j]) for i, j in PAIRS], spread=False)
    summarize(
        "r.number_conflict",
        [bool(figures[i] and figures[j] and figures[i].isdisjoint(figures[j])) for i, j in PAIRS],
        spread=False,
    )
    return features, [*seq, s, q]


def bucket(token):
    digest = hashlib.blake2s(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % WIDTH


@dataclass(frozen=True)
class Features:
    plain: np.ndarray
    names: tuple
    documents: csr_matrix


def extract(inputs):
    names = ()
    values, data, indices, offsets = [], [], [], [0]
    for row in inputs:
        mapping, docs = describe(row)
        if names and tuple(mapping) != names:
            raise ValueError("Inconsistent feature names")
        names = tuple(mapping)
        values.append(list(mapping.values()))
        for doc in docs:
            for index, count in sorted(Counter(map(bucket, doc)).items()):
                data.append(count)
                indices.append(index)
            offsets.append(len(data))
    matrix = csr_matrix((data, indices, offsets), shape=(len(inputs) * 5, WIDTH), dtype=float)
    return Features(np.asarray(values, dtype=float), names, matrix)


@dataclass(frozen=True)
class Basis:
    idf: np.ndarray
    axes: np.ndarray


def tfidf(documents, idf):
    weighted = documents.multiply(idf).tocsr()
    norm = np.sqrt(np.asarray(weighted.power(2).sum(axis=1)).ravel())
    return weighted.multiply((1 / np.maximum(norm, 1e-14))[:, None]).tocsr()


def learn(documents, train):
    from sklearn.decomposition import TruncatedSVD

    take = (5 * np.asarray(train)[:, None] + np.arange(5)).ravel()
    selected = documents[take]
    idf = np.log((len(take) + 1) / (1 + np.asarray((selected > 0).sum(axis=0)).ravel())) + 1
    rank = min(RANK, len(take) - 1)
    svd = TruncatedSVD(rank, n_iter=5, random_state=SEED)
    svd.fit(tfidf(selected, idf))
    return Basis(idf, svd.components_)


def matrix(features, basis):
    """Additional distances in [0, 1]. Two empty vectors have zero distance."""
    y = tfidf(features.documents, basis.idf) @ basis.axes.T
    norms = np.linalg.norm(y, axis=1)
    y = (y / np.maximum(norms, 1e-14)[:, None]).reshape(-1, 5, len(basis.axes))
    empty = (norms < 1e-14).reshape(-1, 5)

    def distance(i, j):
        dots = np.einsum("ij,ij->i", y[:, i], y[:, j])
        delta = np.clip((1 - dots) / 2, 0.0, 1.0)
        delta[(empty[:, i] & empty[:, j]) | (delta < 1e-14)] = 0.0
        return delta

    semantic = {}
    for name, pairs in (
        ("sr.semantic", PAIRS),
        ("sg.source", [(i, 3) for i in range(3)]),
        ("sg.query", [(i, 4) for i in range(3)]),
    ):
        d = np.column_stack([distance(i, j) for i, j in pairs])
        semantic[name + "_mean"] = d.mean(axis=1)
        semantic[name + "_range"] = np.ptp(d, axis=1)
    semantic["sq.distance"] = distance(3, 4)
    return (
        np.column_stack([features.plain, *semantic.values()]),
        features.names + tuple(semantic),
    )


def columns(names, ablation):
    rules = {
        "full": lambda group: True,
        "votes": lambda group: group == "v",
        "no_vote": lambda group: "v" not in group,
        "no_semantic": lambda group: "s" not in group,
        "no_source": lambda group: "q" not in group and "g" not in group,
        "question": lambda group: "q" in group,
    }
    return [i for i, name in enumerate(names) if rules[ablation](name.split(".")[0])]
