"""One-way intake of training data. Rank inputs only, then write isolated labels."""

import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from zipfile import ZipFile

from common import (
    BASE,
    CAP,
    COHORTS,
    HERE,
    TASKS,
    N,
    digest,
    encode,
    json_read,
    lines,
    put,
    rank,
    sha,
)
from prompts import fits, render_task, size

TAB = "2ab782ba42b5808076ac91fec846473aa5315a79"
MIRROR = "484f0c423449b85a0453cbe5226b7a4081441f74"
BOOL = "35b264d03638db9f4ce671b711558bf7ff0f80d5"
TFDS = "252301af4a62f264bddf16491fd0bfe57db8140f"
ROOT = BASE / "sources"
BOOL_SHA = "cc7a79d44479867e8323a7b0c5c1d82edf516ca34912201f9384c3a3d098d8db"
PQ_SHA = "4f028e992c0bd4df30b9f056f4946b64f5c23028034ff0ed5ea467d8538cc623"
TRAIN_BLOBS = {
    "data/train_id.json": "ce7e310c0b3be136aae56718a993df31776fc85e",
    "tokenized_data/train_examples.json": "ec8df38f7ba5ff474333dd6a74d71b53cb548ac4",
}
URLS = {
    "tabfact.zip": f"https://codeload.github.com/wenhuchen/Table-Fact-Checking/zip/{TAB}",
    "tree.json": f"https://api.github.com/repos/wenhuchen/Table-Fact-Checking/git/trees/{TAB}?recursive=1",
    "boolq.jsonl": f"https://raw.githubusercontent.com/byeongkeonLee/boolq_dataset/{MIRROR}/train.jsonl",
    "checksums.tsv": f"https://raw.githubusercontent.com/tensorflow/datasets/{TFDS}/tensorflow_datasets/datasets/bool_q/checksums.tsv",
    "boolq.parquet": f"https://huggingface.co/datasets/google/boolq/resolve/{BOOL}/data/train-00000-of-00001.parquet",
}


def fetch():
    ROOT.mkdir(exist_ok=True, parents=True)
    for filename, url in URLS.items():
        f = ROOT / filename
        if not f.is_file():
            tmp = f.with_suffix(f.suffix + ".part")
            subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(tmp)], check=True)
            tmp.rename(f)


def normalize(text):
    val = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", val))


def add(documents, answers, corpus, uri, title, body, page, pairs):
    # No values or names of label fields are retained in the input record.
    items = []
    for ix, (query, y) in enumerate(pairs):
        if not isinstance(query, str) or not query.strip() or type(y) is not int or y not in (0, 1):
            raise ValueError("Malformed training example")
        uid = corpus + "-" + sha(encode([uri, ix, query]))[:24]
        if uid in answers:
            raise ValueError("Duplicate ID")
        answers[uid] = y
        items.append((uid, query))
    if not title.strip() or not body.strip() or not items:
        raise ValueError("Empty source")
    documents.append(
        {"corpus": corpus, "uri": uri, "title": title, "body": body, "page": page, "items": items}
    )


def ingest():
    import pyarrow.parquet as pq

    documents = []
    answers = {}
    tree = json_read(ROOT / "tree.json")
    assert tree["sha"] == TAB and not tree["truncated"]
    blob = {r["path"]: r["sha"] for r in tree["tree"] if r["type"] == "blob"}
    assert all(blob[k] == v for k, v in TRAIN_BLOBS.items())
    used = {}
    with ZipFile(ROOT / "tabfact.zip") as z:

        def consume(path):
            raw = z.read(f"Table-Fact-Checking-{TAB}/" + path)
            h = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            if h != blob[path]:
                raise ValueError(path)
            used[path] = h
            return raw.decode("utf-8")

        examples = json.loads(consume("tokenized_data/train_examples.json"))
        ids = json.loads(consume("data/train_id.json"))
        assert len(examples) == len(ids) == 13182 and set(ids) == set(examples)
        for file in sorted(ids):
            questions, labels, caption = examples[file]
            body = consume("data/all_csv/" + file).rstrip("\r\n")
            widths = [len(line.split("#")) for line in body.splitlines()]
            assert len(widths) >= 2 and min(widths) == max(widths) and min(widths) > 1
            assert re.fullmatch(r"\d+-\d+-\d+\.html\.csv", file)
            add(
                documents,
                answers,
                "tabfact",
                file,
                caption,
                body,
                file.split("-")[1],
                zip(questions, labels, strict=True),
            )
    assert len(answers) == 92283
    assert BOOL_SHA in (ROOT / "checksums.tsv").read_text()
    assert digest(ROOT / "boolq.jsonl") == BOOL_SHA and digest(ROOT / "boolq.parquet") == PQ_SHA
    google = pq.read_table(ROOT / "boolq.parquet").to_pylist()
    assert len(google) == 9427
    with open(ROOT / "boolq.jsonl", encoding="utf-8") as data:
        for i, (row, copy) in enumerate(zip(data, google, strict=True)):
            row = json.loads(row)
            assert type(row["answer"]) is bool and all(row[k] == v for k, v in copy.items())
            add(
                documents,
                answers,
                "boolq",
                str(i),
                row["title"],
                row["passage"],
                None,
                [(row["question"], int(row["answer"]))],
            )
    return (
        documents,
        answers,
        {
            "training_blob_count": len(used),
            "training_blob_ids_sha256": sha(encode(used)),
            "boolq_training_sha256": BOOL_SHA,
            "google_parquet_sha256": PQ_SHA,
            "urls": URLS,
        },
    )


def shingles(text):
    tokens = normalize(text).split()
    # Exact verification below uses original strings. Compact candidate keys save RAM.
    return {" ".join(tokens[i : i + 5]) for i in range(max(1, len(tokens) - 4))}


def components(docs):
    """Any pair with Jaccard >= .80 must intersect the first n-floor(.8*n)+1 keys
    of the longer list. We index all shorter keys and verify source strings."""
    parents = list(range(len(docs)))
    counts = Counter()

    def find(a):
        while parents[a] != a:
            parents[a] = parents[parents[a]]
            a = parents[a]
        return a

    def join(a, b, why):
        x, y = find(a), find(b)
        if x != y:
            parents[max(x, y)] = min(x, y)
            counts[why] += 1

    index = {}
    sets = []
    for i, doc in enumerate(docs):
        for key in (
            ("title", normalize(doc["title"])),
            ("page", doc["page"]),
            ("body", sha(normalize(doc["body"]))),
        ):
            if key[1]:
                join(i, index.setdefault(key, i), key[0])
        sets.append(
            {
                int.from_bytes(hashlib.sha256(s.encode()).digest()[:12], "big")
                for s in shingles(doc["body"])
            }
        )
    postings = defaultdict(list)
    freq = Counter(k for s in sets for k in s)
    for i in sorted(range(len(sets)), key=lambda n: len(sets[n])):
        a = sets[i]
        minimum = (4 * len(a) + 4) // 5
        first = sorted(a, key=lambda k: (freq[k], k))[: len(a) - minimum + 1]
        candidates = {j for k in first for j in postings.get(k, ()) if len(sets[j]) >= minimum}
        for j in sorted(candidates):
            if find(i) == find(j):
                continue
            b = sets[j]
            shared = len(a & b)
            if shared * 9 < 4 * (len(a) + len(b)):
                continue
            u, v = shingles(docs[i]["body"]), shingles(docs[j]["body"])
            if 5 * len(u & v) >= 4 * len(u | v):
                join(i, j, "near")
        for k in a:
            postings[k].append(i)
    groups = defaultdict(list)
    for i, doc in enumerate(docs):
        groups[find(i)].append(doc)
    return list(groups.values()), dict(counts)


def source(doc):
    if doc["corpus"] == "tabfact":
        return (
            "Caption: "
            + doc["title"]
            + "\nTable (first row is the header, # separates columns):\n"
            + doc["body"]
        )
    return "Article: " + doc["title"] + "\nPassage: " + doc["body"]


def sample(docs):
    groups, merges = components(docs)
    stats = {t: Counter() for t in TASKS}
    counts = Counter()
    selected = {t: [] for t in TASKS}
    for group in groups:
        tasks = {x["corpus"] for x in group}
        mixed = len(tasks) != 1
        gid = sha(encode(sorted((x["corpus"], x["uri"]) for x in group)))
        choices = []
        seen = set()
        for d in group:
            t = d["corpus"]
            c = stats[t]
            c["sources_before_grouping"] += 1
            src = source(d)
            for uid, q in d["items"]:
                c["items"] += 1
                if mixed:
                    c["cross_task_excluded"] += 1
                    continue
                task = render_task(t, src, q)
                if not fits(task):
                    c["length_or_control_excluded"] += 1
                    continue
                if task in seen:
                    c["duplicate_task_excluded"] += 1
                    continue
                seen.add(task)
                c["eligible_items"] += 1
                row = {
                    "id": uid,
                    "group": gid,
                    "task": task,
                    "uri": d["uri"],
                    "task_sha256": sha(task),
                }
                choices.append((rank("item", t, gid, uid), row))
        if mixed:
            counts["mixed_groups"] += 1
        elif not choices:
            stats[t]["groups_with_no_eligible_item"] += 1
        else:
            selected[t].append(min(choices, key=lambda p: p[0])[1])
            stats[t]["eligible_groups"] += 1
    for t, rows in selected.items():
        rows.sort(key=lambda row: rank("group", t, row["group"]))
        assert len({r["group"] for r in rows}) == len(rows)
        stats[t]["max_task_weighted_bytes"] = max((size(r["task"]) for r in rows), default=0)
    return selected, dict(corpora=stats, merges=merges, groups=len(groups), **counts)


def split(rows):
    count = min(CAP, len(rows) - COHORTS * N)
    if count < 1200:
        raise ValueError("Too few fresh groups for the study")
    return {
        **{f"pilot-{j}": rows[N * j : N * (j + 1)] for j in range(COHORTS)},
        "future": rows[N * COHORTS : N * COHORTS + count],
    }


def roster(rows):
    return [{k: r[k] for k in ("id", "group", "task_sha256")} for r in rows]


def prepare():
    docs, answers, origin = ingest()
    print("Extracted training examples", len(answers), flush=True)
    missing = [
        d for d in docs if d["corpus"] == "tabfact" and normalize(d["title"]) in ("none", "")
    ]
    docs = [
        d for d in docs if d["corpus"] != "tabfact" or normalize(d["title"]) not in ("none", "")
    ]
    selected, report = sample(docs)
    report["tabfact_missing_caption_tables"] = len(missing)
    report["tabfact_missing_caption_items"] = sum(len(x["items"]) for x in missing)
    taken = set()
    freezes = {}
    for t, rows in selected.items():
        for cohort, subset in split(rows).items():
            ids = {r["group"] for r in subset}
            if taken & ids:
                raise ValueError("Source overlap")
            taken.update(ids)
            k = f"{cohort}/{t}.jsonl"
            lines(BASE / "inputs" / k, subset)
            lines(BASE / "keys" / k, ({"id": r["id"], "label": answers[r["id"]]} for r in subset))
            path = HERE / "rosters" / k
            lines(path, roster(subset))
            freezes[k] = {
                "items": len(subset),
                "roster_sha256": digest(path),
                "inputs_sha256": digest(BASE / "inputs" / k),
                "keys_sha256": digest(BASE / "keys" / k),
            }
    keys = [normalize(d["title"]) for d in docs]
    t_titles = {k for k, d in zip(keys, docs) if d["corpus"] == "tabfact"}
    b_titles = {k for k, d in zip(keys, docs) if d["corpus"] == "boolq"}
    report["shared_normalized_titles_before_filter"] = len(t_titles & b_titles)
    put(HERE / "intake.json", {"report": report, "origin": origin, "splits": freezes})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    if ap.parse_args().fetch:
        fetch()
    prepare()
