"""One-way private SciTail v1.1 ingestion. Only train members are opened."""

import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

URL = "https://ai2-public-datasets.s3.amazonaws.com/scitail/SciTailV1.1.zip"
ZIP_SHA = "3fccd37350a94ca280b75998568df85fc2fc62843a3198d644fcbf858e6943d5"
MEMBERS = {
    "tsv": "SciTailV1.1/tsv_format/scitail_1.0_train.tsv",
    "snli": "SciTailV1.1/snli_format/scitail_1.0_train.txt",
    "predictor": "SciTailV1.1/predictor_format/scitail_1.0_structure_train.jsonl",
    "dgem": "SciTailV1.1/dgem_format/scitail_1.0_structure_train.tsv",
}
# During metadata verification AI2 redirected to a public viewer with 22 examples.
# Verify their identities and reserve a larger prefix *before* any sampling.
PREVIEW_SHA = "75ec936ea63a5b2f607c7127230420cccbda473ea3ca4be27c2ed696a780d8aa"
RESERVE = 100
SEED = 730109
BASE = Path("artifacts/reviewer/expansion")
CONTROL = re.compile(
    r"<\|[^>\n]+?\|>|</?(?:s|start_of_turn|end_of_turn|think)>|\[/?INST\]|VERDICT\s+(YES|NO)",
    re.IGNORECASE,
)


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def digest(obj):
    return hashlib.sha256(encode(obj).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Item:
    uid: str
    premise: str
    hypothesis: str
    question: str | None


def unpack(data):
    """Verify aligned training formats. Drop answer, annotator and graph metadata here."""
    pairs = []
    for line in data["tsv"].decode().splitlines():
        premise, hypothesis, label = line.split("\t")  # literal quotes in source text
        if label not in ("entails", "neutral"):
            raise ValueError("Unknown SciTail train label")
        pairs.append((premise, hypothesis, label))

    snli_labels = {"entailment": "entails", "neutral": "neutral"}
    for expected, line in zip(pairs, data["snli"].splitlines(), strict=True):
        record = json.loads(line)
        if (
            record["sentence1"],
            record["sentence2"],
            snli_labels.get(record["gold_label"]),
        ) != expected:
            raise ValueError("TSV and SNLI disagree")

    annotated = []
    known = set()
    for raw, graph in zip(data["predictor"].splitlines(), data["dgem"].splitlines(), strict=True):
        record = json.loads(raw)
        p, h, label, _ = graph.decode().split("\t")
        if (record["sentence1"], record["sentence2"], record["gold_label"]) != (p, h, label):
            raise ValueError("Predictor and DGEM disagree")
        question = record["question"]
        if not isinstance(question, str) or not normalize(question):
            raise ValueError("Malformed original question")
        annotated.append((p, h, label, question))
        known.add((p, h))

    # The predictor omits nine rows. Match its *ordered* subsequence, preserving
    # distinct questions even for duplicate premise-hypothesis pairs.
    items, keys = [], {}
    iterator = iter(annotated)
    for p, h, label in pairs:
        question = None
        if (p, h) in known:
            row = next(iterator, None)
            if row is None or row[:3] != (p, h, label):
                raise ValueError("Predictor does not align to TSV")
            question = row[3]
        uid = "scitail-" + digest(["1.1", "train", p, h, question])
        if uid in keys:
            raise ValueError("Repeated train identity")
        items.append(Item(uid, p, h, question))
        keys[uid] = int(label == "entails")
    if next(iterator, None) is not None:
        raise ValueError("Unmatched predictor rows")
    return items, keys


def training(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ZIP_SHA:
            raise ValueError("SciTail archive checksum mismatch")
        with ZipFile(stream) as zipped:
            data = {key: zipped.read(name) for key, name in MEMBERS.items()}
    items, keys = unpack(data)
    preview = [(r.premise, r.hypothesis) for r in items[:22]]
    if len(items) != 23596 or digest(preview) != PREVIEW_SHA:
        raise ValueError("Unexpected training file or preview membership")
    origin = {
        "url": URL,
        "version": "1.1",
        "split": "train",
        "zip_sha256": ZIP_SHA,
        "member_sha256": {name: hashlib.sha256(data[k]).hexdigest() for k, name in MEMBERS.items()},
        "preview_pair_sha256": PREVIEW_SHA,
    }
    return items, keys, origin


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def shingles(normalized):
    tokens = normalized.split()
    return frozenset(" ".join(tokens[i : i + 5]) for i in range(max(1, len(tokens) - 4)))


def near_pairs(texts):
    """All pairs at Jaccard >= 1/2, with a flag for the primary cutoff of 4/5."""
    sets = [shingles(text) for text in texts]
    frequencies = Counter(k for keys in sets for k in keys)
    postings = defaultdict(list)
    for i in sorted(range(len(sets)), key=lambda i: len(sets[i])):
        a = sets[i]
        # Any qualifying pair shares at least ceil(len(a)/2) keys, so at least
        # one of them occurs in this prefix, even for a tie at the threshold.
        required = (len(a) + 1) // 2
        prefix = sorted(a, key=lambda k: (frequencies[k], k))[: len(a) - required + 1]
        candidates = {j for k in prefix for j in postings[k] if len(sets[j]) >= required}
        for j in sorted(candidates):
            b = sets[j]
            shared = len(a & b)
            union = len(a) + len(b) - shared
            if 2 * shared >= union:
                yield i, j, 5 * shared >= 4 * union
        for k in a:
            postings[k].append(i)


class Components:
    def __init__(self, n):
        self.parents = list(range(n))

    def root(self, i):
        while i != self.parents[i]:
            self.parents[i] = self.parents[self.parents[i]]
            i = self.parents[i]
        return i

    def join(self, i, j):
        a, b = self.root(i), self.root(j)
        self.parents[max(a, b)] = min(a, b)
        return a != b


def components(items):
    strict = Components(len(items))
    loose = Components(len(items))
    counts = Counter()
    owners = {}
    roles = defaultdict(set)
    for i, row in enumerate(items):
        for role in ("question", "hypothesis", "premise"):
            raw = getattr(row, role)
            if raw is None or not (text := normalize(raw)):
                continue
            roles[role].add(text)
            j = owners.setdefault(text, i)  # also handles matches across roles
            counts["exact_joins"] += strict.join(i, j)
            loose.join(i, j)
    indexes = list(owners.values())
    for i, j, strong in near_pairs(owners):
        a, b = indexes[i], indexes[j]
        if strong:
            counts["near_joins"] += strict.join(a, b)
        loose.join(a, b)
    for role, texts in roles.items():
        counts["unique_normalized_" + role] = len(texts)
    return strict, loose, counts


def defect(row, multiplicity):
    if row.question is None:
        return "missing_question"
    if multiplicity > 1:
        return "repeated_pair"
    for text in (row.premise, row.hypothesis):
        if not normalize(text):
            return "no_alphanumeric_text"
        if CONTROL.search(text) or any(
            ch == "\ufffd" or unicodedata.category(ch).startswith("C") for ch in text
        ):
            return "control_or_nonprinting"
    return None


def task(item, group):
    return {
        "id": item.uid,
        "group": group,
        "corpus": "scitail",
        "source": item.premise,
        "query": item.hypothesis,
        "task": (
            "Does the premise entail the hypothesis? Answer YES if entailed and NO otherwise, "
            "including when the premise is neutral.\n\n"
            f"Premise: {item.premise}\n\nHypothesis: {item.hypothesis}"
        ),
    }


def rank(items, reserved):
    """Consume unlabeled records only. Build both graphs before filtering any row."""
    identities = {row.uid for row in items}
    if len(identities) != len(items) or not reserved <= identities:
        raise ValueError("Invalid SciTail identities or quarantine")
    strict, loose, stats = components(items)
    groups = defaultdict(list)
    for i in range(len(items)):
        groups[strict.root(i)].append(i)
    blocked = {loose.root(i) for i, x in enumerate(items) if x.uid in reserved}
    counts = Counter((x.premise, x.hypothesis) for x in items)
    stats.update(
        train_rows=len(items),
        unique_pairs=len(counts),
        primary_components=len(groups),
        reserved_rows=len(reserved),
        largest_component_rows=max(map(len, groups.values()), default=0),
    )
    excluded = Counter()
    sensitivity = defaultdict(list)
    inputs = []
    for root, members in groups.items():
        gid = "scitail-g-" + digest(sorted(items[i].uid for i in members))
        if loose.root(root) in blocked:
            stats["quarantined_components"] += 1
            excluded["preview_quarantine"] += len(members)
            continue
        choices = []
        for i in members:
            x = items[i]
            if reason := defect(x, counts[x.premise, x.hypothesis]):
                excluded[reason] += 1
            else:
                choices.append(x)
        if not choices:
            stats["empty_components"] += 1
            continue
        stats["eligible_pairs"] += len(choices)
        chosen = min(choices, key=lambda x: digest([SEED, "item", "scitail", gid, x.uid]))
        inputs.append(task(chosen, gid))
        sensitivity[loose.root(root)].append(gid)

    # Close weak components before selecting a budget tier. This preserves links
    # through intermediate records and through groups dropped by a later cap.
    links = sorted(
        list(pair) for group in sensitivity.values() for pair in combinations(sorted(group), 2)
    )
    inputs.sort(key=lambda row: digest([SEED, "group", "scitail", row["group"]]))
    stats.update(
        eligible_groups=len(inputs),
        sensitivity_components=len(sensitivity),
        sensitivity_links=len(links),
        max_task_bytes=max((len(row["task"].encode()) for row in inputs), default=0),
    )
    return inputs, links, {"counts": dict(stats), "excluded_rows": dict(excluded)}


def write_once(path, content):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(content)


def prepare(archive, base):
    items, keys, origin = training(archive)
    inputs, links, audit = rank(items, {r.uid for r in items[:RESERVE]})
    rows = "".join(encode(r) + "\n" for r in inputs).encode()
    references = "".join(
        encode({"id": r["id"], "label": keys[r["id"]]}) + "\n" for r in inputs
    ).encode()
    stage = base / "staging/scitail"
    audit["origin"] = origin
    audit["inputs_sha256"] = hashlib.sha256(rows).hexdigest()
    write_once(base / "keys/scitail.jsonl", references)
    write_once(stage / "inputs.jsonl", rows)
    write_once(stage / "source_links.json", (encode(links) + "\n").encode())
    write_once(stage / "audit.json", (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode())
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=BASE / "dev/scitail/SciTailV1.1.zip")
    parser.add_argument("--base", type=Path, default=BASE, help="Fresh private destination root")
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(prepare(args.archive, args.base), indent=2, sort_keys=True))
