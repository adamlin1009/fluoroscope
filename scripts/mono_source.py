"""Build text-free pilot and evaluation packets for the five-judge test."""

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
from dissent_source import sources as summaries
from hh_source import SIZES, contains, first
from hh_source import location as previous_location
from hh_source import manifest as previous
from hh_source import verify as verify_old
from reward_source import DOC as REWARD
from reward_source import checked, norm, path, scalar

DOC = Path("docs/research/monotone")
CACHE = Path("artifacts/reviewer/monotone-v1")
PIN = "e76c58a37ead6806fdfacb8c44683d1de5142371a44ea4a9c0af285b24afc3c9"
DOMAINS = ("Factuality", "Focus", "Math", "Precise IF", "Safety")


def sources():
    f = DOC / "sources.csv"
    if hashlib.sha256(f.read_bytes()).hexdigest() != PIN:
        raise ValueError("Manifest changed")
    rows = read(f)
    rank = read(REWARD / "selection/rank.csv")
    if (
        len(rows) != 19
        or rows[0]["part"] != "reference"
        or any(r["model"] != rank[int(r["rank"]) - 1]["model"] for r in rows[1:])
    ):
        raise ValueError("Candidate panel changed")
    return rows


def location(r):
    return CACHE / (
        "source.parquet" if r["part"] == "reference" else f"rank-{r['rank']}.json"
    )


def fetch(r):
    target = location(r)
    if target.exists():
        verify_old(target, r)
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    link = (
        f"https://huggingface.co/datasets/allenai/{r['repo']}/resolve/{r['version']}/"
        + quote(r["path"])
    )
    for i in range(4):
        try:
            with TemporaryDirectory(dir=CACHE) as tmp:
                name = Path(tmp) / "part"
                with (
                    urllib.request.urlopen(link, timeout=60) as req,
                    name.open("xb") as f,
                ):
                    while buf := req.read(1 << 20):
                        f.write(buf)
                        if f.tell() > int(r["bytes"]):
                            raise ValueError("Object too large")
                verify_old(name, r)
                name.rename(target)
            return
        except (OSError, ValueError):
            if i == 3:
                raise RuntimeError(f"Failed to retrieve rank {r['rank']}") from None
            time.sleep(2**i)


def retrieve():
    with ThreadPoolExecutor(4) as pool:
        for j, _ in enumerate(pool.map(fetch, sources()), 1):
            print(j, "of 19 inputs verified", flush=True)


def prior():
    checked(path().read_bytes())
    seen = {
        digest(norm(s))
        for s in pq.read_table(path(), columns=["prompt"])["prompt"].to_pylist()
    }
    tasks = [r for r in previous() if r["part"] == "reference"] + [summaries()[0]]
    if {r["name"] for r in tasks} != set(SIZES) | {"summarize"}:
        raise ValueError("Missing reference set")
    for r in tasks:
        f = previous_location(r)
        verify_old(f, r)
        seen.update(first(x) for x in pq.read_table(f, columns=["prompt"]).to_pylist())
    return seen


def pilot(h):
    return int(digest("fluoroscope-rb2-v1/" + h), 16) % 3 == 0


def candidates(refs, seen):
    kept = {}
    excluded = Counter()
    for x in refs:
        tag = x["subset"]
        if tag == "Ties":
            excluded["other_format"] += 1
            continue
        if tag not in DOMAINS or len(x["chosen"]) != 1 or len(x["rejected"]) != 3:
            raise ValueError("Nonstandard four-way comparison")
        h = digest(norm(x["prompt"]))
        a = tuple(norm(t) for t in x["chosen"] + x["rejected"])
        if not norm(x["prompt"]) or not all(a) or len(set(a)) != 4:
            excluded["response"] += 1
            continue
        if h in seen:
            excluded["overlap"] += 1
            continue
        key = tag, x["id"]
        if key in kept:
            raise ValueError("Duplicate subset and ID")
        order = sorted(range(4), key=lambda i: digest("order/" + a[i]))
        rival = 1 + int(digest("reject/" + h), 16) % 3
        kept[key] = {
            "prompt": norm(x["prompt"]),
            "group": h,
            "answers": a,
            "order": order,
            "rival": rival,
        }
    return kept, excluded


def scores(raw, model, items):
    if raw.get("model_type") != "Seq. Classifier":
        raise ValueError("not classifier")
    if raw.get("model") != model:
        raise ValueError("different model path")
    fields = ("subset", "id", "num_correct", "text", "scores", "results")
    if any(not isinstance(raw.get(k), list) for k in fields) or any(
        len(raw[k]) != 1865 for k in fields
    ):
        raise ValueError("unexpected schema")
    keys = list(zip(raw["subset"], raw["id"], strict=True))
    pos = {k: i for i, k in enumerate(keys)}
    repeats = {k for k, v in Counter(keys).items() if v > 1}
    result = {}
    bad = Counter()
    for key, x in items.items():
        if key in repeats:
            bad["ambiguous"] += 1
            continue
        if key not in pos:
            bad["absent"] += 1
            continue
        i = pos[key]
        if (
            raw["num_correct"][i] != 1
            or len(raw["text"][i]) != 4
            or any(
                not contains(render, (x["prompt"],), ans)
                for render, ans in zip(raw["text"][i], x["answers"], strict=True)
            )
        ):
            bad["text"] += 1
            continue
        try:
            a = [scalar(s) for s in raw["scores"][i]]
            if len(a) != 4:
                raise ValueError
        except (TypeError, ValueError):
            bad["score"] += 1
            continue
        if a.count(max(a)) == 1 and raw["results"][i] != int(a[0] == max(a)):
            raise ValueError("strict top direction")
        result[key] = a
    return result, bad


def judge(r, items):
    label = r["model"]
    meta = {
        "rank": r["rank"],
        "model": label,
        "namespace": label.split("/")[0],
        "eligible": len(items),
        "absent": "",
        "ambiguous": "",
        "text": "",
        "score": "",
        "matched": "",
        "status": "eligible",
    }
    with location(r).open() as f:
        raw = json.load(f)
    try:
        selected, bad = scores(raw, label, items)
        meta.update({k: bad[k] for k in ("absent", "ambiguous", "text", "score")})
        meta["matched"] = len(selected)
        if len(selected) < 0.97 * len(items):
            raise ValueError("below 97%")
    except ValueError as e:
        meta["status"] = str(e)
        selected = None
    return meta, selected


def ordered(score, model, item, order):
    """Scores and within-tie priorities in canonical answer order."""
    a = [score[i] for i in order]
    tie = [
        digest("tie/" + model + "/" + item["group"] + "/" + item["answers"][i])
        for i in order
    ]
    indices = sorted(range(len(a)), key=lambda i: (a[i], tie[i]))
    return a, [indices.index(i) for i in range(len(a))]


def export(out, items, keys, selected, stage):
    rows, truths, columns = [], [], []
    for k in keys:
        x = items[k]
        o = x["order"]
        if stage == "pilot":
            o = [i for i in o if i in (0, x["rival"])]
        identity = digest(k[0] + "/" + k[1])
        rows.append({"id": identity, "task": k[0], "group": x["group"]})
        truths.append({"id": identity, "reference": o.index(0)})
        columns.append(o)
    write(out / (stage + "_index.csv"), rows)
    write(out / (stage + "_labels.csv"), truths)
    votes = []
    matrix = []
    ties = 0
    for rank, (model, data) in selected.items():
        decisions = []
        for r, k, order in zip(rows, keys, columns, strict=True):
            a, b = ordered(data[k], model, items[k], order)
            ties += int(len(set(a)) < len(a))
            decisions.append("".join(map(str, b)))
            if stage == "evaluation":
                matrix.append(
                    {
                        "id": r["id"],
                        "rank": rank,
                        **{f"s{i}": s for i, s in enumerate(a)},
                    }
                )
        votes.append({"rank": rank, "model": model, "ordering": "".join(decisions)})
    write(out / (stage + "_votes.csv"), votes)
    if matrix:
        write(out / "evaluation_scores.csv", matrix)
    return {
        "stage": stage,
        "rows": len(keys),
        "groups": len({v["group"] for v in rows}),
        "models": len(selected),
        "tied_ballots": ties,
        **{name: sum(r["task"] == name for r in rows) for name in DOMAINS},
    }


def build(out):
    rows = sources()
    for r in rows:
        verify_old(location(r), r)
    ref = pq.read_table(location(rows[0])).to_pylist()
    if len(ref) != 1865:
        raise ValueError("Source counts changed")
    items, drop = candidates(ref, prior())
    roster = []
    selected = {}
    used = set()
    for r in rows[1:]:
        meta, values = judge(r, items)
        roster.append(meta)
        if values is None:
            continue
        if meta["namespace"] in used:
            meta["status"] = "lower rank in namespace"
            continue
        meta["status"] = "included"
        used.add(meta["namespace"])
        selected[int(r["rank"])] = r["model"], values
    out.mkdir(parents=True)
    write(out / "roster.csv", roster)
    print(
        "Inputs",
        len(ref),
        "eligible",
        len(items),
        "excluded",
        drop,
        "judge status",
        Counter(r["status"] for r in roster),
    )
    if len(selected) < 8:
        raise ValueError("Fewer than eight namespaces")
    all_keys = sorted(k for k in items if all(k in m for _, m in selected.values()))
    early = {}
    later = []
    for k in all_keys:
        group = items[k]["group"]
        if pilot(group):
            early.setdefault(group, k)
        else:
            later.append(k)
    stats = [
        export(out, items, keys, selected, part)
        for part, keys in (("pilot", list(early.values())), ("evaluation", later))
    ]
    print(stats)
    write(out / "coverage.csv", stats)
    write(
        out / "filters.csv",
        [
            {
                "input": len(ref),
                **dict(sorted(drop.items())),
                "eligible": len(items),
                "common": len(all_keys),
                "pilot_repeats": len(all_keys) - len(early) - len(later),
            }
        ],
    )
    if stats[0]["rows"] < 450 or len(later) < 900 or stats[1]["Safety"] < 200:
        raise ValueError("Failed coverage")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["fetch", "build"])
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    if a.action == "fetch":
        retrieve()
    elif a.out:
        build(a.out)
    else:
        cli.error("build requires --out")
