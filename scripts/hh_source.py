"""Fetch the pinned public comparisons and build text-free, split packets."""

import argparse
import hashlib
import json
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import pyarrow.parquet as pq
from committee_source import digest, read, write
from reward_source import REV, checked, norm, path, scalar

DOC = Path("docs/research/audit-transfer")
CACHE = Path("artifacts/reviewer/preference-v1")
SHA = "a6e80f70f9279d8af1a1756681977cfc84faf6833344a99df78ba30643cf7012"
REF = "0d1fa41424b53512142c01579802f6a5143aebfb"
SIZES = {"anthropic_harmless": 2266, "anthropic_helpful": 6192}


def manifest():
    source = DOC / "sources.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError("Transfer manifest changed")
    rows = read(source)
    if len(rows) != 15 or len({r["file"] for r in rows}) != 15:
        raise ValueError("Unexpected number of sources")
    return rows


def location(row):
    if row["part"] == "reference":
        return CACHE / (row["name"] + ".parquet")
    return CACHE / row["file"]


def verify(filename, row):
    with filename.open("rb") as f:
        value = hashlib.file_digest(f, "sha256").hexdigest()
    if filename.stat().st_size != int(row["bytes"]) or value != row["sha256"]:
        raise ValueError("Unexpected external archive bytes")


def fetch(row):
    target = location(row)
    if target.exists():
        verify(target, row)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    is_data = row["part"] == "reference"
    repo = "preference-test-sets" if is_data else "reward-bench-results"
    revision = REF if is_data else REV
    link = (
        f"https://huggingface.co/datasets/allenai/{repo}/resolve/{revision}/"
        + quote(row["file"])
    )
    for attempt in range(4):
        try:
            with TemporaryDirectory(dir=target.parent) as tmp:
                filename = Path(tmp) / "part"
                with (
                    urllib.request.urlopen(link, timeout=80) as res,
                    filename.open("xb") as f,
                ):
                    while block := res.read(1 << 20):
                        f.write(block)
                        if f.tell() > int(row["bytes"]):
                            raise ValueError("Larger than manifest")
                verify(filename, row)
                filename.rename(target)
            return
        except (OSError, ValueError):
            if attempt == 3:
                raise RuntimeError(f"Retrieval failed for {target.name}") from None
            time.sleep(3**attempt)


def retrieve():
    with ThreadPoolExecutor(3) as pool:
        for i, _ in enumerate(pool.map(fetch, manifest()), 1):
            print(i, "of 15 external objects verified", flush=True)


def first(row):
    if not row["prompt"] or row["prompt"][0]["role"] != "user":
        raise ValueError("Unexpected conversation structure")
    return digest(norm(row["prompt"][0]["content"]))


def pilot(h):
    return int(digest("fluoroscope-hh-v1/" + h), 16) % 3 == 0


def reason(row, source, other):
    if first(row) in source:
        return "original"
    if first(row) in other:
        return "other_target"
    if not all(norm(t["content"]) for t in row["prompt"]):
        return "empty_turn"
    a, b = norm(row["chosen"]), norm(row["rejected"])
    if not a or not b or a == b:
        return "identical_or_empty"
    return ""


def reference(sources):
    checked(path().read_bytes())
    original = {
        digest(norm(t))
        for t in pq.read_table(path(), columns=["prompt"]).column(0).to_pylist()
    }
    raw = {
        r["name"]: pq.read_table(location(r)).to_pylist()
        for r in sources
        if r["part"] == "reference"
    }
    groups = {t: {first(r) for r in d} for t, d in raw.items()}
    sets = {}
    audit = {}
    for task, items in raw.items():
        if len(items) != SIZES[task] or len({x["id"] for x in items}) != len(items):
            raise ValueError("Unexpected reference counts")
        other = next(g for t, g in groups.items() if t != task)
        excluded = Counter()
        sets[task] = {}
        for x in items:
            why = reason(x, original, other)
            if why:
                excluded[why] += 1
                continue
            h = first(x)
            chosen, rejected = digest(x["chosen"]), digest(x["rejected"])
            conv = json.dumps(x["prompt"], sort_keys=True, separators=(",", ":"))
            sets[task][x["id"]] = {
                "id": x["id"],
                "first_sha256": h,
                "pair_sha256": digest(
                    digest(conv) + min(chosen, rejected) + max(chosen, rejected)
                ),
                "pilot": pilot(h),
                "answer": int(chosen < rejected),
                "turns": tuple(norm(j["content"]) for j in x["prompt"]),
                "chosen": norm(x["chosen"]),
                "rejected": norm(x["rejected"]),
            }
        audit[task] = {
            "task": task,
            "total": len(items),
            **{
                k: excluded[k]
                for k in (
                    "original",
                    "other_target",
                    "empty_turn",
                    "identical_or_empty",
                )
            },
            "eligible": len(sets[task]),
        }
    return sets, audit


def contains(rendered, turns, answer):
    if not isinstance(rendered, str):
        return False
    text = norm(rendered)
    offset = 0
    for value in (*turns, answer):
        ix = text.find(value, offset)
        if ix < 0:
            return False
        offset = ix + len(value)
    return True


def encode(raw, task, items):
    if raw.get("model_type") != "Seq. Classifier":
        raise ValueError("other model type")
    fields = (
        "id",
        "subset",
        "text_chosen",
        "text_rejected",
        "scores_chosen",
        "scores_rejected",
        "results",
    )
    if (
        any(not isinstance(raw.get(k), list) for k in fields)
        or len({len(raw[k]) for k in fields}) != 1
    ):
        raise ValueError("incomplete score columns")
    positions = {}
    for j, (s, i) in enumerate(zip(raw["subset"], raw["id"], strict=True)):
        if s == task:
            if i in positions:
                raise ValueError("duplicate id")
            positions[i] = j
    votes = {}
    status = Counter()
    for key, x in items.items():
        if key not in positions:
            status["absent"] += 1
            continue
        j = positions[key]
        if not all(
            contains(raw["text_" + side][j], x["turns"], x[side])
            for side in ("chosen", "rejected")
        ):
            status["text"] += 1
            continue
        try:
            chosen = scalar(raw["scores_chosen"][j])
            rejected = scalar(raw["scores_rejected"][j])
        except ValueError:
            status["score"] += 1
            continue
        if chosen == rejected:
            votes[key] = "T"
        elif raw["results"][j] != int(chosen > rejected):
            raise ValueError("score direction")
        else:
            votes[key] = str(int((chosen > rejected) == bool(x["answer"])))
    return votes, status


def select(items, model, raw, task):
    row = {
        "task": task,
        "model": model,
        "total": len(items),
        "absent": "",
        "text": "",
        "score": "",
        "matched": "",
        "status": "",
    }
    try:
        if raw.get("model") != model:
            raise ValueError("model name differs")
        votes, reason = encode(raw, task, items)
        row.update({k: reason[k] for k in ("absent", "text", "score")})
        row["matched"] = len(votes)
        if len(votes) < 0.97 * len(items):
            raise ValueError("below 97%")
    except ValueError as e:
        row["status"] = str(e)
        return row, None
    row["status"] = "included"
    return row, votes


def export(out, task, items, accepted, detail):
    keys = sorted(i for i in items if all(i in model for model in accepted.values()))
    target = out / task
    target.mkdir()
    tie_count = 0
    detail["models"] = len(accepted)
    detail["namespaces"] = len({m.split("/")[0] for m in accepted})
    detail["common"] = len(keys)
    for split in ["pilot", "evaluation"]:
        sel = [i for i in keys if items[i]["pilot"] == (split == "pilot")]
        if split == "pilot":
            tied = {
                i for i in sel if any(model[i] == "T" for model in accepted.values())
            }
            tie_count = len(tied)
            sel = [i for i in sel if i not in tied]
        detail[split] = len(sel)
        detail[split + "_clusters"] = len({items[i]["first_sha256"] for i in sel})
        if not sel or not accepted:
            continue
        write(
            target / (split + "_index.csv"),
            (
                {k: items[i][k] for k in ("id", "first_sha256", "pair_sha256")}
                for i in sel
            ),
        )
        write(
            target / (split + "_votes.csv"),
            (
                {"model": m, "votes": "".join(v[i] for i in sel)}
                for m, v in sorted(accepted.items())
            ),
        )
        write(
            target / (split + "_labels.csv"),
            ({"id": i, "reference": items[i]["answer"]} for i in sel),
        )
    detail["pilot_tied"] = tie_count
    pmin, emin = (450, 1100) if task == "anthropic_harmless" else (1000, 3000)
    detail["passed"] = int(
        detail["models"] >= 8
        and detail["namespaces"] >= 4
        and detail["pilot"] >= pmin
        and detail["evaluation"] >= emin
    )
    print(detail, flush=True)


def build(out):
    sources = manifest()
    for r in sources:
        verify(location(r), r)
    sets, notes = reference(sources)
    roster = []
    accepted = {t: {} for t in sets}
    for row in sources:
        if row["part"] != "scores":
            continue
        with location(row).open() as f:
            raw = json.load(f)
        for task, items in sets.items():
            cov, votes = select(items, row["name"], raw, task)
            roster.append(cov)
            if votes is not None:
                accepted[task][row["name"]] = votes
        del raw
    out.mkdir(parents=True)
    for name, items in sets.items():
        export(out, name, items, accepted[name], notes[name])
    write(out / "coverage.csv", list(notes.values()))
    write(out / "roster.csv", roster)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fetch", "build"))
    p.add_argument("--out", type=Path)
    opts = p.parse_args()
    if opts.action == "fetch":
        retrieve()
    elif opts.out:
        build(opts.out)
    else:
        p.error("build requires --out")
