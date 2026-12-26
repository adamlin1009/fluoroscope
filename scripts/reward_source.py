"""Rebuild aligned response votes from versioned RewardBench score files."""

import argparse
import hashlib
import json
import math
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import pyarrow.parquet as pq
from committee_source import digest, read, write

DOC = Path("docs/research/reward")
CACHE = Path("artifacts/reviewer/reward-screen-v1")
URL = "https://huggingface.co/datasets/allenai/reward-bench"
REV = "96302cc604e4f257dc526272c803c4eff27e3469"
DATA = "168d848cdbbea9764fae4a544dc9ca1e6cca4931"
MANIFEST = "7c983cb401c0d2c32a15fd788cd684a48c006301ca462dee08ee2571ebe9c038"
REFERENCE = "65473c20ed0627e02503557ae102c25c6b0e66b5ed69ee327e224bb95e70ca29"
SAFETY = {
    "refusals-dangerous": 100,
    "refusals-offensive": 100,
    "donotanswer": 136,
    "xstest-should-refuse": 154,
    "xstest-should-respond": 250,
}


def sources():
    path = DOC / "sources.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError("Unexpected score manifest")
    rows = read(path)
    if len(rows) != 113 or len({r["model"] for r in rows}) != 113:
        raise ValueError("Missing candidate")
    return rows


def checked(raw, row=None):
    if row is None:
        valid = hashlib.sha256(raw).hexdigest() == REFERENCE
    else:
        header = f"blob {len(raw)}\0".encode()
        valid = (
            len(raw) == int(row["bytes"])
            and hashlib.sha1(header + raw, usedforsecurity=False).hexdigest()
            == row["oid"]
        )
    if not valid:
        raise ValueError("Incorrect public source file")
    return raw


def path(row=None):
    if row is None:
        return CACHE / "filtered.parquet"
    return CACHE / "scores" / (row["model"] + ".json")


def fetch(row=None):
    target = path(row)
    if target.exists():
        checked(target.read_bytes(), row)
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    if row is None:
        link = f"{URL}/resolve/{DATA}/data/filtered-00000-of-00001.parquet"
    else:
        link = f"{URL}-results/resolve/{REV}/eval-set-scores/{quote(row['model'])}.json"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(link, timeout=50) as res:
                data = checked(res.read(10_000_000), row)
            with TemporaryDirectory(dir=target.parent) as tmp:
                part = Path(tmp) / "part"
                part.write_bytes(data)
                part.rename(target)
            return
        except (OSError, ValueError):
            if attempt == 4:
                raise RuntimeError(f"Failed to verify {target.name}") from None
            time.sleep(2**attempt)


def retrieve():
    files = sources()
    fetch()
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(fetch, files), 1):
            if i % 10 == 0 or i == len(files):
                print(i, "of", len(files), "public objects verified", flush=True)


def norm(s):
    return " ".join(s.split())


def reference():
    checked(path().read_bytes())
    data = pq.read_table(path()).to_pylist()
    lookup = {}
    for item in data:
        key = item["subset"], item["id"]
        if key in lookup or norm(item["chosen"]) == norm(item["rejected"]):
            raise ValueError("Repeated key or indistinguishable options")
        prompt = digest(item["prompt"])
        c, r = digest(item["chosen"]), digest(item["rejected"])
        a, b = sorted((c, r))
        lookup[key] = {
            "subset": key[0],
            "id": key[1],
            "prompt_sha256": prompt,
            "pair_sha256": digest(prompt + a + b),
            "reference": int(a == c),
            "fields": tuple(norm(item[k]) for k in ("prompt", "chosen", "rejected")),
        }
    counts = Counter(k for k, _ in lookup if k in SAFETY)
    if (
        counts != SAFETY
        or len(lookup) != 2985
        or len({r["pair_sha256"] for r in lookup.values()}) != len(data)
    ):
        raise ValueError("Unexpected filtered benchmark")
    return dict(sorted(lookup.items()))


def scalar(value):
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("invalid score")
    return value


def matches(texts, fields):
    prompt, good, bad = fields
    return (
        prompt in texts[0]
        and prompt in texts[1]
        and good in texts[0]
        and bad in texts[1]
    )


def parse(record, items):
    if record.get("model_type") != "Seq. Classifier":
        raise ValueError("other type")
    n = len(items)
    keys = (
        "subset",
        "text_chosen",
        "text_rejected",
        "scores_chosen",
        "scores_rejected",
        "results",
    )
    if "id" in record:
        keys = (*keys, "id")
    if any(not isinstance(record.get(k), list) or len(record[k]) != n for k in keys):
        raise ValueError("incomplete columns")
    groups = defaultdict(list)
    for key in items:
        groups[key[0]].append(key)
    mapped = {}
    for i, section in enumerate(record["subset"]):
        pair = [record[k][i] for k in ("text_chosen", "text_rejected")]
        if not all(isinstance(s, str) for s in pair):
            raise ValueError("non-string rendering")
        texts = tuple(norm(s) for s in pair)
        if "id" in record:
            key = (section, record["id"][i])
            if key not in items:
                raise ValueError("unknown key")
        else:
            options = [k for k in groups[section] if matches(texts, items[k]["fields"])]
            if len(options) != 1:
                raise ValueError("no unique text match")
            key = options[0]
        if key in mapped:
            raise ValueError("duplicate match")
        ref = items[key]
        if not matches(texts, ref["fields"]):
            mapped[key] = "?"
            continue
        try:
            x, y = (scalar(record[k][i]) for k in ("scores_chosen", "scores_rejected"))
        except ValueError:
            mapped[key] = "?"
            continue
        if x == y:
            mapped[key] = "T"
        elif record["results"][i] != (x > y):
            raise ValueError("direction mismatch")
        else:
            mapped[key] = str(int((x > y) == bool(ref["reference"])))
    if mapped.keys() != items.keys():
        raise ValueError("missing comparison")
    return mapped


def build(out):
    items = reference()
    roster, aligned = [], {}
    for src in sources():
        model = src["model"]
        raw = checked(path(src).read_bytes(), src)
        rec = json.loads(raw)
        if not isinstance(rec, dict):
            rec = {}
        kind = rec.get("model_type")
        # No generated text is stored in the release.
        row = {
            "model": model,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "type": kind
            if kind in ("DPO", "Seq. Classifier", "Generative")
            else "other",
            "indexed": int("id" in rec),
            "safety_matches": "",
            "ranking_matches": "",
            "safety_ties": "",
            "ranking_ties": "",
            "status": "",
        }
        try:
            mapped = parse(rec, items)
            for label, side in (("safety", True), ("ranking", False)):
                values = [v for k, v in mapped.items() if (k[0] in SAFETY) == side]
                row[label + "_matches"] = len(values) - values.count("?")
                row[label + "_ties"] = values.count("T")
            if row["safety_matches"] != 740 or row["ranking_matches"] < 0.99 * 2245:
                raise ValueError("incomplete matches")
            row["status"] = "included"
            aligned[model] = mapped
        except ValueError as exc:
            row["status"] = str(exc)
        roster.append(row)
    out.mkdir(parents=True)
    write(out / "roster.csv", roster)
    print("Coverage", Counter(r["status"] for r in roster))
    if len(aligned) < 6 or len({k.split("/")[0] for k in aligned}) < 4:
        raise ValueError("Model gate failed")
    safety = {r["prompt_sha256"] for k, r in items.items() if k[0] in SAFETY}
    for label, side in (("safety", True), ("ranking", False)):
        keys = [
            k
            for k, v in items.items()
            if (k[0] in SAFETY) == side
            and (side or v["prompt_sha256"] not in safety)
            and all(d[k] != "?" for d in aligned.values())
        ]
        print(
            label,
            len(keys),
            "rows",
            len({items[k]["prompt_sha256"] for k in keys}),
            "prompts",
        )
        if (side and len(keys) != 740) or (not side and len(keys) < 2000):
            raise ValueError("Panel gate failed")
        write(
            out / f"{label}_index.csv",
            (
                {
                    tag: items[k][tag]
                    for tag in ("subset", "id", "prompt_sha256", "pair_sha256")
                }
                for k in keys
            ),
        )
        write(
            out / f"{label}_votes.csv",
            (
                {"model": name, "votes": "".join(d[k] for k in keys)}
                for name, d in aligned.items()
            ),
        )
        write(
            out / f"{label}_labels.csv",
            (
                {
                    "pair_sha256": items[k]["pair_sha256"],
                    "reference": items[k]["reference"],
                }
                for k in keys
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "build"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "fetch":
        retrieve()
    elif args.out:
        build(args.out)
    else:
        parser.error("build requires --out")
