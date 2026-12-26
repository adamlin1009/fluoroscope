"""Fetch versioned public HELM results or regenerate text-free response matrices."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

DOC = Path("docs/research/committee")
MANIFEST = "a02b65b4b20d68a4eb499c2e05f9770b8e946099e1bfbed020cb217f527dcbd4"
CACHE = Path("artifacts/reviewer/committee-v1/raw")
URL = "https://storage.googleapis.com/crfm-helm-public/"
TASKS = {"boolq": ("no", "yes"), "imdb": ("negative", "positive")}
PARTS = ("run_spec", "instances", "display_predictions")
LIMIT = 1000
MIN_VALID = 990


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Empty output {path.name}")
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sources():
    src = DOC / "sources.csv"
    if hashlib.sha256(src.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError("Changed source versions")
    rows = read(src)
    if len(rows) != 390 or len({(r["key"], r["task"], r["part"]) for r in rows}) != 390:
        raise ValueError("Incomplete source manifest")
    return rows


def path(row):
    return CACHE / row["task"] / row["key"] / (row["part"] + ".json.gz")


def check(row, raw):
    if (
        len(raw) != int(row["size"])
        or hashlib.md5(raw, usedforsecurity=False).hexdigest() != row["md5"]
    ):
        raise ValueError("Size or transport checksum mismatch")
    if not raw.startswith(b"\x1f\x8b"):
        raise ValueError("Expected stored gzip bytes")
    return raw


def fetch(row):
    target = path(row)
    if target.exists():
        check(row, target.read_bytes())
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    url = URL + row["name"] + "?generation=" + row["generation"]
    request = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    for i in range(4):
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                raw = check(row, response.read(int(row["size"]) + 1))
            with TemporaryDirectory(dir=target.parent) as d:
                part = Path(d) / "part"
                part.write_bytes(raw)
                part.rename(target)
            return
        except (OSError, ValueError) as error:
            if i == 3:
                raise RuntimeError(f"Could not load {row['name']}") from error
            time.sleep(2**i)


def retrieve():
    rows = sources()
    with ThreadPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(fetch, rows), 1):
            if i % 30 == 0:
                print("Verified", i, "of", len(rows), "objects", flush=True)


def parse_vote(task, text):
    if not isinstance(text, str):
        return "?"
    labels = TASKS[task]
    text = text.casefold().lstrip()
    matches = list(re.finditer(r"\b(" + "|".join(labels) + r")\b", text))
    if not matches or matches[0].start() != 0 or len({v[1] for v in matches}) != 1:
        return "?"
    return str(labels.index(matches[0][1]))


def validate_spec(task, key, spec):
    adapter = spec["adapter_spec"]
    model = adapter["model"]
    if (
        spec["name"].partition(",")[0] != f"{task}:model={key}"
        or model.replace("/", "_") != key
        or spec["scenario_spec"]["args"].get("only_contrast", False)
        or adapter["method"] != "generation"
        or adapter["num_outputs"] != 1
        or adapter["max_train_instances"] != 5
        or adapter["max_eval_instances"] != LIMIT
        or adapter["temperature"] != 0
        or adapter["num_train_trials"] not in (1, 3)
    ):
        raise ValueError("Unexpected run specification")
    return model, adapter["num_train_trials"]


def items(task, instances):
    original = {}
    for item in instances:
        if item.get("perturbation") is not None:
            continue
        key = item["id"]
        if item["split"] != "valid" or key in original:
            raise ValueError("Repeated ID or wrong split")
        doc = item["input"]["text"]
        if task == "boolq" and doc.count("\nQuestion:") != 1:
            raise ValueError("Missing question boundary")
        cluster = doc.rsplit("\nQuestion:", 1)[0] if task == "boolq" else doc
        known = [
            r["output"]["text"].casefold()
            for r in item["references"]
            if "correct" in r["tags"]
        ]
        if len(known) != 1 or known[0] not in TASKS[task]:
            raise ValueError("Nonbinary reference")
        original[key] = (digest(doc), digest(cluster), str(TASKS[task].index(known[0])))
    if len(original) != LIMIT or len({v[0] for v in original.values()}) != LIMIT:
        raise ValueError("Expected 1000 unique inputs")
    panel = digest("\n".join(",".join(v) for v in sorted(original.values())))
    return panel, original


def responses(task, original, trials, predictions):
    answers, truncated = {}, {}
    for p in predictions:
        if p.get("perturbation") is not None:
            continue
        idx = p["instance_id"], p["train_trial_index"]
        if idx in answers or idx[0] not in original or idx[1] not in range(trials):
            raise ValueError("Unexpected prediction index")
        answers[idx] = parse_vote(task, p.get("predicted_text"))
        value = p.get("stats", {}).get("prompt_truncated")
        if value not in (None, 0, 1):
            raise ValueError("Unexpected truncation marker")
        truncated[idx] = str(int(value)) if value is not None else "?"
    keys = sorted(original, key=lambda k: original[k])
    for t in range(trials):
        bits = "".join(answers.get((k, t), "?") for k in keys)
        cuts = "".join(truncated.get((k, t), "?") for k in keys)
        yield {
            "trial": t,
            "parsed": LIMIT - bits.count("?"),
            "missing": sum((k, t) not in answers for k in keys),
            "truncated": cuts.count("1"),
            "truncation_unknown": cuts.count("?"),
            "votes": bits,
        }


def load(task, key, parts):
    spec = parts["run_spec"]
    name, trials = validate_spec(task, key, spec)
    panel, original = items(task, parts["instances"])
    return (
        panel,
        original,
        [
            {
                "key": key,
                "model": name,
                "provider": name.split("/")[0],
                "trials": trials,
                "panel": panel,
                **row,
            }
            for row in responses(task, original, trials, parts["display_predictions"])
        ],
    )


def build(out):
    rows = sources()
    out.mkdir(parents=True)
    hashes = []
    for task in TASKS:
        panels, runs, excluded = {}, {}, {}
        group = [r for r in rows if r["task"] == task]
        for key, files in groupby(group, key=lambda r: r["key"]):
            parts = {}
            for r in files:
                raw = check(r, path(r).read_bytes())
                hashes.append(
                    {
                        "task": task,
                        "key": key,
                        "part": r["part"],
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
                parts[r["part"]] = json.loads(gzip.decompress(raw))
            if set(parts) != set(PARTS) or key in runs:
                raise ValueError("Incomplete source")
            try:
                panel, original, results = load(task, key, parts)
            except ValueError as exc:
                excluded[key] = str(exc)
                continue
            panels[panel] = original
            runs[key] = results
        freq = Counter(v[0]["panel"] for v in runs.values())
        if not freq:
            raise ValueError(f"No valid specifications: {Counter(excluded.values())}")
        chosen = min(freq, key=lambda k: (-freq[k], k))
        keys = sorted(set(excluded) | set(runs))
        if len(keys) != 65:
            raise ValueError("Missing candidate")
        roster = []
        matrix = []
        for key in keys:
            current = runs.get(key, [])
            reason = excluded.get(key)
            if current:
                first = current[0]
                if first["panel"] != chosen:
                    reason = "other panel"
                else:
                    matrix.extend(current)
                    if first["parsed"] < MIN_VALID:
                        reason = "below parsing threshold"
            roster.append(
                {
                    "key": key,
                    "status": reason or "included",
                    "panel": current[0]["panel"] if current else "",
                    "trial0_parsed": current[0]["parsed"] if current else "",
                }
            )
        write(out / f"{task}_runs.csv", roster)
        write(out / f"{task}_votes.csv", matrix)
        questions = [
            dict(zip(("input_sha256", "cluster_sha256", "truth"), v, strict=True))
            for v in sorted(panels[chosen].values())
        ]
        write(out / f"{task}_items.csv", questions)
        print(
            task,
            Counter(x["status"] for x in roster),
            "panel sizes",
            sorted(freq.values()),
            flush=True,
        )
    write(out / "downloads.csv", hashes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["fetch", "build"])
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.action == "fetch":
        retrieve()
    elif args.out:
        build(args.out)
    else:
        cli.error("build requires --out")
