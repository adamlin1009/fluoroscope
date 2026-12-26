"""Recount eligible JudgeFolio tasks from two metadata files, without item data."""

import csv
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REF = "fdb7ff612f6277b8deb1debf3f6813df268a8d99"
FILES = {
    "data/tasks.csv": "10464bb8b9fe8f94c59998db494cf1e4f8293af62b65a998113a74ecd4116cac",
    "code/protocol.json": "35b8813707edb6933556d6dca5c721f059530725a1a166c40a104dab8bd9f69e",
}


def metadata(name, folder):
    expected = FILES[name]
    if folder:
        raw = (Path(folder) / Path(name).name).read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/Chao1208/judgefolio/{REF}/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected metadata for {name}")
    return raw.decode()


def main(folder=None):
    tasks = list(csv.DictReader(metadata("data/tasks.csv", folder).splitlines()))
    exclusions = json.loads(metadata("code/protocol.json", folder))["excluded"]
    print("task,family,items,clusters,eligible_same_family_training_tasks")
    binary = [t for t in tasks if t["n_labels"] == "2"]
    released = [t for t in binary if t["gold_released"] == "1"]
    train = [t for t in released if t["split"] == "train"]
    test = [t for t in released if t["split"] == "test"]
    for t in test:
        if t["n_items_majority"] != t["n_items"]:
            raise ValueError("Missing references in an included task")
        count = sum(
            r["family"] == t["family"]
            and r["source_unit"] != t["source_unit"]
            and r["task"] not in exclusions.get(t["task"], [])
            for r in train
        )
        print(t["task"], t["family"], t["n_items"], t["n_clusters"], count, sep=",")
    for rows in (train, test):
        print(
            rows[0]["split"],
            len(rows),
            "tasks,",
            len({t["family"] for t in rows}),
            "families,",
            len({t["source_unit"] for t in rows}),
            "sources,",
            sum(int(t["n_items_majority"]) for t in rows),
            "labeled items,",
            sum(int(t["n_clusters"]) for t in rows),
            "clusters",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
