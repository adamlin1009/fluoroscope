"""Fetch only DIAL PandaLM and screen archived orders with human labels hidden."""

import argparse
import csv
import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from fluoroscope.consensus import opportunity

REV = "425d3151702327c9523a183487cff05e2fd9486b"
SOURCE = "https://huggingface.co/datasets/CSML/DIAL/resolve/" + REV
REFS = "data/pandalm_prepared.parquet"
VOTES = "responses.parquet"
FILES = {
    REFS: "878d3be20e02c4b4c37f3896775d625f5cfbb73045eeaf8af720a0bf0301e6f8",
    VOTES: "6b7580a43a73f34ee34b2b94693fb16bbec3e6282b1d7aac8afbbf797481197e",
}
PANELS = {
    "api": (
        "anthropic-claude-haiku-4.5-batch-direct",
        "google-gemini-3.1-flash-lite-batch-minimal",
        "openai-gpt-4.1-nano-batch-direct",
    ),
    "open": (
        "ollama-llama-3.3-70b-direct",
        "ollama-mistral-small-3.2-24b-direct",
        "ollama-qwen3-30b-a3b-direct",
    ),
}
ORDER = ("original_anonymous", "swapped_anonymous")
LABELS = ("model_a", "model_b", "tie")
MISSING = -1
TIE = 2
FIELDS = (
    "record_id",
    "dataset_index",
    "panel_judge",
    "judge",
    "choice",
    "canonical_verdict",
    "condition_id",
    "response_order_default",
    "displayed_a_original_side",
    "displayed_b_original_side",
    "is_anonymous",
    "raw_response",
)


def verified(cache, file, fetch=False):
    expected = FILES[file]
    path = cache / Path(file).name
    if not path.exists() and fetch:
        with urllib.request.urlopen(f"{SOURCE}/pandalm/{file}", timeout=60) as r:
            raw = r.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unexpected archive")
        cache.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Pinned checksum mismatch for {file}")
    return path


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def groups(prompts):
    def key(p):
        if not isinstance(p, str) or not p.strip():
            raise ValueError("Missing question")
        return hashlib.sha256(" ".join(p.casefold().split()).encode()).digest()

    distinct, index = np.unique([key(p) for p in prompts], return_inverse=True)
    return index, index < (2 * len(distinct)) // 5


@dataclass(frozen=True)
class Board:
    names: tuple
    groups: np.ndarray
    pilot: np.ndarray
    votes: np.ndarray
    checks: list

    def subset(self, names):
        return self.votes[:, [self.names.index(j) for j in names]]


def assemble(meta, rows):
    names = tuple(sorted({r["panel_judge"] for r in rows}))
    ids = [r["id"] for r in meta]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate comparison")
    group, pilot = groups([r["prompt"] for r in meta])
    vote = np.full((len(ids), len(names), 2), MISSING, dtype=np.int8)
    direct = dict.fromkeys(names, 0)
    retried = dict.fromkeys(names, 0)
    for r in rows:
        i = r["dataset_index"]
        name = r["panel_judge"]
        j = names.index(name)
        o = ORDER.index(r["condition_id"])
        if not 0 <= i < len(ids) or ids[i] != r["record_id"]:
            raise ValueError("Record mapping")
        if vote[i, j, o] != MISSING:
            raise ValueError("Duplicate response")
        if (
            not r["is_anonymous"]
            or r["response_order_default"] != (o == 0)
            or r["displayed_a_original_side"] != LABELS[o]
            or r["displayed_b_original_side"] != LABELS[1 - o]
        ):
            raise ValueError("Invalid order")
        choice = ("a", "b", "c").index(r["choice"])
        code = TIE if choice == TIE else choice ^ o
        if LABELS[code] != r["canonical_verdict"]:
            raise ValueError("Inconsistent canonical verdict")
        vote[i, j, o] = code
        m = re.fullmatch(
            r"([abc])\s+[1-5]", (r["raw_response"] or "").strip().casefold()
        )
        if m:
            if m[1] != r["choice"]:
                raise ValueError("Direct generation conflicts with parser")
            direct[name] += 1
        retried[name] += int(r["judge"] != name)
    checks = []
    for j, name in enumerate(names):
        a = vote[:, j]
        both = ((a >= 0) & (a < 2)).all(1)
        checks.append(
            {
                "judge": name,
                "recorded": int((a != MISSING).sum()),
                "missing": int((a == MISSING).sum()),
                "tie": int((a == TIE).sum()),
                "raw_contract": direct[name],
                "other_alias": retried[name],
                "both_decisive": int(both.sum()),
                "changed": int(((a[:, 0] != a[:, 1]) & both).sum()),
            }
        )
    return Board(names, group, pilot, vote, checks)


def load(cache, fetch=False):
    # Neither parquet projection exposes the human preference.
    meta = pq.read_table(
        verified(cache, REFS, fetch), columns=["id", "prompt"]
    ).to_pylist()
    data = pq.read_table(
        verified(cache, VOTES, fetch), columns=list(FIELDS)
    ).to_pylist()
    board = assemble(meta, data)
    if board.votes.shape != (945, 22, 2) or len(data) != 41213:
        raise ValueError("Archive changed")
    return board


def complete(x):
    return ((x == 0) | (x == 1)).all(axis=(1, 2))


def disputed(x):
    return complete(x) & (np.ptp(x, axis=(1, 2)) != 0)


def screen(board, out):
    rows = []
    focal = {}
    for panel in combinations(board.names, 3):
        x = board.subset(panel)
        keep = complete(x)
        label = next((k for k, s in PANELS.items() if panel == s), "")
        values = (
            opportunity(x[keep])
            if keep.any()
            else {
                "complete": 0,
                "active": 0,
                "coverage": "",
                "max_gain": "",
                "max_range": "",
                "max_wrong_range": "",
            }
        )
        row = dict(
            panel=label,
            first=panel[0],
            second=panel[1],
            third=panel[2],
            pilot_eligible=int((board.pilot & disputed(x)).sum()),
            **values,
        )
        rows.append(row)
        if label:
            focal[label] = row
    if set(focal) != set(PANELS):
        raise ValueError("Named panel unavailable")
    write(out / "screen.csv", rows)
    write(out / "checks.csv", board.checks)
    widths = np.array([r["max_range"] for r in rows if r["complete"]])
    info = {
        "preference_columns_read": False,
        "revision": REV,
        "sha256": FILES,
        "records": len(board.groups),
        "groups": len(set(board.groups)),
        "pilot": int(board.pilot.sum()),
        "pilot_groups": len(set(board.groups[board.pilot])),
        "trios": len(rows),
        "with_cases": len(widths),
        "median_range": float(np.median(widths)),
        "below_one_point": int((widths < 0.01).sum()),
        "focal": focal,
    }
    (out / "screen.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    print(json.dumps(screen(load(args.cache, args.fetch), args.out), indent=2))
