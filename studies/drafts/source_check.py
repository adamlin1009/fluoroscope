"""Direct all-pairs audit of the allocated texts only, independent of source ingestion."""

import unicodedata
from array import array
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, triu

from common import BASE, HERE, digest, json_read, put, records, sha


def words(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(x if x.isalnum() else " " for x in normalized).split()


def matrix(bodies):
    """Index literal n-grams, with no hash pruning or overlap candidate filter."""
    keys = {}
    offsets = array("i", [0])
    columns = array("i")
    for s in bodies:
        tokens = words(s)
        if not tokens:
            raise ValueError("Empty body")
        units = {" ".join(tokens[j : j + 5]) for j in range(max(1, len(tokens) - 4))}
        columns.extend(sorted(keys.setdefault(u, len(keys)) for u in units))
        offsets.append(len(columns))
    return csr_matrix(
        (
            np.ones(len(columns), dtype=np.int32),
            np.frombuffer(columns, dtype=np.int32),
            np.frombuffer(offsets, dtype=np.int32),
        ),
        shape=(len(offsets) - 1, len(keys)),
    )


def describe(ids, texts, capture=None):
    x = matrix(texts)
    count = np.diff(x.indptr)
    hits = triu(x @ x.T, k=1, format="coo")
    total = count[hits.row] + count[hits.col] - hits.data
    shortest = np.minimum(count[hits.row], count[hits.col])
    jaccard = hits.data / total
    high = hits.data * 5 >= 4 * total
    aligned = hits.data * 5 >= 4 * shortest
    pairs = Counter()
    for i, j in zip(hits.row[aligned], hits.col[aligned], strict=True):
        pairs[" | ".join(sorted([ids[i], ids[j]]))] += 1
    if capture is not None:
        for k in np.flatnonzero(aligned):
            i = int(hits.row[k])
            j = int(hits.col[k])
            capture.append(
                {
                    "i": i,
                    "j": j,
                    "intersection": int(hits.data[k]),
                    "union": int(total[k]),
                    "smaller": int(shortest[k]),
                }
            )
    size = len(texts)
    return {
        "documents": size,
        "all_pairs": size * (size - 1) // 2,
        "distinct_shingles": x.shape[1],
        "jaccard_at_least_080": int(high.sum()),
        "largest_jaccard": float(jaccard.max(initial=0)),
        "shorter_body_overlap_at_least_080": int(aligned.sum()),
        "overlap_by_split": dict(sorted(pairs.items())),
    }


def extract(task, source):
    heading, body, end = (
        ("Caption: ", "\nTable (first row is the header, # separates columns):\n", "\n\nClaim: ")
        if task == "tabfact"
        else ("Article: ", "\nPassage: ", "\n\nQuestion: ")
    )
    prefix, marker, q = source.rpartition(end)
    if not q.strip() or not marker:
        raise ValueError("Truncated query")
    left, marker, data = prefix.partition(body)
    if not marker or not data.strip():
        raise ValueError("Truncated source")
    title = left.split("\n\n" + heading, 1)[1]
    if task == "tabfact":
        widths = {line.count("#") for line in data.splitlines()}
        if len(widths) != 1 or not min(widths):
            raise ValueError("Truncated table")
    return " ".join(words(title)), data


def audit_sources():
    intake = json_read(HERE / "intake.json")
    ids = []
    groups = []
    overlap = []
    texts = []
    titles = set()
    pages = set()
    for name, meta in sorted(intake["splits"].items()):
        corpus = name.split("/")[1].split(".")[0]
        f = BASE / "inputs" / name
        if digest(f) != meta["inputs_sha256"]:
            raise ValueError("Altered split")
        for rec in records(f):
            if (
                set(rec) != {"id", "group", "task", "task_sha256", "uri"}
                or sha(rec["task"]) != rec["task_sha256"]
            ):
                raise ValueError("Unexpected input")
            title, text = extract(corpus, rec["task"])
            if not title or title in titles:
                raise ValueError("Repeated title")
            titles.add(title)
            if corpus == "tabfact":
                page = rec["uri"].split("-")[1]
                if page in pages:
                    raise ValueError("Repeated article number")
                pages.add(page)
            ids.append(name[:-6])
            groups.append(rec["group"])
            texts.append(text)
    stats = describe(ids, texts, overlap)
    if stats["jaccard_at_least_080"]:
        raise ValueError("Possible near-duplicate")
    stats.update(
        unique_titles=len(titles),
        unique_tabfact_page_ids=len(pages),
        intake_sha256=digest(HERE / "intake.json"),
    )
    put(HERE / "source_check.json", stats)
    pairs = []
    for record in overlap:
        i = record.pop("i")
        j = record.pop("j")
        pairs.append(
            dict(left=groups[i], right=groups[j], left_split=ids[i], right_split=ids[j], **record)
        )
    put(HERE / "source_links.json", sorted(pairs, key=lambda x: (x["left"], x["right"])))
    print({k: v for k, v in stats.items() if k != "overlap_by_split"})


if __name__ == "__main__":
    audit_sources()
