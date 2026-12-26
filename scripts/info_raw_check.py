"""Trace each reference to Stanford and recount SHP from the original score pairs.

This check uses votes for or against the recorded answer directly, with
explicit signed integer weights. It never calls the fit or evaluation modules.
"""

import argparse
import hashlib
import json
import math
import urllib.request
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from committee_source import read, write
from hh_source import CACHE, location, verify
from info_source import DOC, sources
from mono_limits import distribution
from mono_rules import MONOTONE, positive_weights

REV = "e94b5f32602712d78ed494fe79105b1959396686"
PIN = "9e5208a9a27ba777daa67a3fe7df7c5074233fcec9aaf8f177137064946fea30"
WEIGHTS = np.stack([positive_weights(mask) for mask in MONOTONE])
BALLOTS = np.array(list(product((-1, 1), repeat=5)))
WINS = BALLOTS @ WEIGHTS.T > 0
PATTERNS = [*combinations(range(5), 1), *combinations(range(5), 2)]


def check(a, b):
    delta = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    if not math.isfinite(delta) or delta > 1e-9:
        raise ArithmeticError("Raw tally does not match")
    return delta


def original(row):
    domain = row["community"]
    file = CACHE / "original/shp" / (domain + ".json")
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/stanfordnlp/SHP/resolve/{REV}/{domain}/test.json"
        with (
            TemporaryDirectory(dir=file.parent) as tmp,
            urllib.request.urlopen(url, timeout=60) as res,
        ):
            part = Path(tmp) / "part"
            part.write_bytes(res.read(int(row["bytes"]) + 1))
            verify(part, row)
            part.rename(file)
    verify(file, row)
    with file.open() as fd:
        for line in fd:
            yield json.loads(line)


def pair(r):
    if r["labels"] not in (0, 1):
        raise ValueError("Expected binary Stanford labels")
    a, b = ("A", "B") if r["labels"] == 1 else ("B", "A")
    k = (r["history"], r["human_ref_" + a], r["human_ref_" + b])
    return (
        k,
        (r["score_" + a] > r["score_" + b]),
        (r["created_at_utc_" + a] > r["created_at_utc_" + b]),
    )


def match(records, refs):
    # AllenAI's conversion notebook first filters, shuffles and then keeps
    # the first row per post. Matching by text alone is ambiguous on one post.
    chosen = {}
    keys = Counter()
    for i in np.random.default_rng(42).permutation(len(records)):
        p = records[i]
        chosen.setdefault(p["post_id"], p)
        keys[pair(p)[0]] += 1
    if len(chosen) != len(refs):
        raise ValueError("Unexpected number of original posts")
    output = Counter()
    for p, r in zip(chosen.values(), refs, strict=True):
        group = r["subset"]
        actual, high, late = pair(p)
        key = (r["prompt"][0]["content"], r["chosen"], r["rejected"])
        if (
            group != p["domain"]
            or actual != key
            or keys[key[0], key[2], key[1]]
            or not high
            or not late
        ):
            raise ValueError(
                "Stanford conversion differs in order, text, score or time"
            )
        output[group, "exact"] += 1
        output[group, "nonunique_text"] += int(keys[key] > 1)
    return output


def lineage(refs):
    index = DOC / "original.csv"
    if hashlib.sha256(index.read_bytes()).hexdigest() != PIN:
        raise ValueError("Original SHP manifest changed")
    lines = []
    records = []
    for row in read(index):
        group = row["community"] + "_test"
        total = 0
        start = len(records)
        posts = set()
        for p in original(row):
            if p["domain"] != group:
                raise ValueError("Unexpected Stanford domain")
            total += 1
            if p["score_ratio"] > 1.5 and p["score_A"] + p["score_B"] > 10:
                records.append(p)
                posts.add(p["post_id"])
        lines.append(
            {
                "community": group,
                "source_pairs": total,
                "eligible": len(records) - start,
                "one_per_post": len(posts),
            }
        )
    counts = match(records, refs)
    for row in lines:
        row["exact_later_higher"] = counts[row["community"], "exact"]
        row["nonunique_text"] = counts[row["community"], "nonunique_text"]
    return lines


def scores(source, keys):
    with location(source).open() as fd:
        raw = json.load(fd)
    ix = {
        i: k
        for k, (name, i) in enumerate(zip(raw["subset"], raw["id"], strict=True))
        if name == "shp"
    }
    pos = [ix[i] for i in keys]
    if len(ix) != 1741 or len(ix) != raw["subset"].count("shp"):
        raise ValueError("SHP row set changed")
    a, b = (
        np.asarray([raw["scores_" + key][i] for i in pos], dtype=float).reshape(
            len(pos)
        )
        for key in ("chosen", "rejected")
    )
    if not np.isfinite(a - b).all():
        raise ValueError("Invalid scores")
    reported = np.array([raw["results"][i] for i in pos])
    correct = np.sign(a - b).astype(int)
    strict = correct != 0
    check(reported[strict].astype(float), (correct[strict] > 0).astype(float))
    return correct


def direct(files, refs):
    prior = read(DOC / "prior/order.csv")
    names = [r["model"] for r in prior]
    path = DOC / "votes"
    raw = {s["name"]: s for s in files[1:]}
    before = read(DOC / "decisions/teams.csv")
    hist = Counter(int(r["non_safety_ranks"].split()[0]) for r in before)
    models = [
        {
            "model": m,
            "historical_position": j + 1,
            "historical_pct": prior[j]["historical_agreement_pct"],
            "selected_as_leader": hist[int(prior[j]["non_safety_rank"])],
        }
        for j, m in enumerate(names)
    ]
    idx = []
    spans = {}
    for key in ("pilot", "evaluation"):
        start = len(idx)
        idx.extend(int(r["id"]) for r in read(path / f"{key}_index.csv"))
        spans[key] = slice(start, len(idx))
    if len(set(idx)) != len(idx):
        raise ValueError("Overlapping IDs")
    order = np.column_stack([scores(raw[m], idx) for m in names])
    for key, s in spans.items():
        codes = {r["model"]: r["votes"] for r in read(path / f"{key}_votes.csv")}
        y = np.array([int(r["reference"]) for r in read(path / f"{key}_labels.csv")])
        for j, m in enumerate(names):
            ballot = np.array([0 if v == "T" else 2 * int(v) - 1 for v in codes[m]])
            check(order[s, j], (2 * y - 1) * ballot)
            models[j][key + "_pct"] = 50 * (1 + order[s, j].mean())
            models[j][key + "_ties"] = int((order[s, j] == 0).sum())
    table = {r["id"]: r for r in refs}
    raw_lengths = []
    for i in idx[spans["evaluation"]]:
        r = table[i]
        a, b = [len(r[k].split()) for k in ("chosen", "rejected")]
        raw_lengths.append(100 * int(a > b) + 50 * int(a == b))
    check(raw_lengths, [float(r["longer"]) for r in read(DOC / "results/cases.csv")])
    return names, order[spans["pilot"]], order[spans["evaluation"]], models


def frequencies(v):
    """Count all completions of tied votes with equal probability."""
    complete = np.ones((len(v), len(BALLOTS)), dtype=bool)
    for i in range(5):
        item = v[:, i, None]
        complete &= (item == 0) | (item == BALLOTS[:, i])
    return complete / complete.sum(axis=1, keepdims=True)


def train(pilot, ids):
    # Fit against all 25 judgments as weighted ballots. No minority encoding.
    selected = pilot[np.ptp(pilot, axis=1) > 0]
    hits = (selected @ WEIGHTS.T > 0).astype(np.int16)
    majority = BALLOTS.sum(axis=1) > 0
    changes = (WINS != majority[:, None]).sum(axis=0)
    choice = np.zeros(len(WEIGHTS))
    member = np.zeros(5)
    for start in range(0, len(ids), 1024):
        sample = ids[start : start + 1024]
        score = hits[sample].sum(axis=1, dtype=np.int16)
        best = score == score.max(axis=1, keepdims=True)
        fewest = np.where(best, changes, 33).min(axis=1, keepdims=True)
        ties = best & (changes == fewest)
        choice += (ties / ties.sum(axis=1, keepdims=True)).sum(axis=0)
        count = selected[sample].sum(axis=1)
        single = count == count.max(axis=1, keepdims=True)
        member += (single / single.sum(axis=1, keepdims=True)).sum(axis=0)
    return choice / len(ids), member / len(ids)


def cells(pilot, freq):
    total = int((np.ptp(pilot, axis=1) > 0).sum())
    weights = np.zeros((2, 351))
    for coalition in PATTERNS:
        word = -np.ones(5, dtype=int)
        word[list(coalition)] = 1
        plus = int((pilot == word).all(axis=1).sum())
        minus = int((pilot == -word).all(axis=1).sum())
        gain = (
            freq[(BALLOTS == word).all(axis=1)].item()
            - freq[(BALLOTS == -word).all(axis=1)].item()
        )
        weights[len(coalition) - 1] += gain * distribution(total, plus + minus, plus)
    return weights


def recount(names, x, y, draws):
    priority = {
        r["model"]: int(r["non_safety_rank"]) for r in read(DOC / "prior/order.csv")
    }
    teams = read(DOC / "decisions/teams.csv")
    summary = read(DOC / "results/teams.csv")
    panels = [
        sorted(t, key=names.index)
        for t in combinations(sorted(names), 5)
        if len({m.split("/")[0] for m in t}) == 5
    ]
    ids = np.load(draws / "pilot_ids.npy", allow_pickle=False, mmap_mode="r")
    if len(panels) != len(ids) or ids.shape[1:] != (16384, 25):
        raise ValueError("Unexpected draw count")
    signed = np.zeros((2, 351))
    estimates = []
    tables = []
    for j, (panel, row, s) in enumerate(zip(panels, teams, summary, strict=True)):
        if list(map(int, row["non_safety_ranks"].split())) != [
            priority[m] for m in panel
        ]:
            raise ValueError("Inconsistent team identity")
        ix = [names.index(m) for m in panel]
        p = x[:, ix]
        freq = frequencies(y[:, ix])
        rule, select = train(p, ids[j])
        error = check(rule, list(map(float, row["weights"].split())))
        direct = (
            np.column_stack(
                [
                    freq @ (WINS @ rule),
                    freq @ ((BALLOTS > 0) @ select),
                    freq @ (BALLOTS.sum(axis=1) > 0),
                    freq @ (BALLOTS[:, 0] > 0),
                ]
            )
            * 100
        )
        estimates.append(direct)
        keys = ("weighted", "single", "majority", "historical")
        mismatch = check(direct.mean(axis=0), [float(s[k]) for k in keys])
        tables.append(
            {
                "team": j,
                "max_probability_error": error,
                "max_agreement_error_pp": mismatch,
                **dict(zip(keys, direct.mean(axis=0), strict=True)),
            }
        )
        signed += cells(p, freq.mean(axis=0)) * 100 / len(teams)
    per_case = np.mean(estimates, axis=0)
    error = check(
        per_case, [[float(r[k]) for k in keys] for r in read(DOC / "results/cases.csv")]
    )
    weighted, single, majority, leader = per_case.mean(axis=0)
    ceiling = majority + signed.clip(min=0).sum()
    primary = next(
        r for r in read(DOC / "results/finite.csv") if r["features"] == "counts_size"
    )
    check(
        [weighted, ceiling],
        [float(primary[k]) for k in ("weighted_pct", "ceiling_pct")],
    )
    return tables, {
        "teams": len(teams),
        "items": len(y),
        "audit_draws": len(teams) * ids.shape[1],
        "weighted_pct": weighted,
        "single_pct": single,
        "historical_pct": leader,
        "majority_pct": majority,
        "counts_size_pct": ceiling,
        "difference_pp": weighted - ceiling,
        "max_case_error_pp": error,
        "max_team_error_pp": max(r["max_agreement_error_pp"] for r in tables),
        "max_fit_error": max(r["max_probability_error"] for r in tables),
    }


def run(draws, out):
    files = sources()
    for f in files:
        verify(location(f), f)
    refs = pq.read_table(location(files[0])).to_pylist()
    rows = lineage(refs)
    names, pilot, evaluation, models = direct(files, refs)
    checks, summary = recount(names, pilot, evaluation, draws)
    out.mkdir(parents=True)
    write(out / "original.csv", rows)
    write(out / "models.csv", models)
    write(out / "teams.csv", checks)
    write(out / "summary.csv", [summary])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("draws", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.draws, args.out)
