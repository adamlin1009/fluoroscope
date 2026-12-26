"""Check votes and both outcomes starting from candidate zero in the public files.

No use of the main ballot encoding, gain calculation, or tournament lookup.
Inputs to this check are the raw sources, ID lists and frozen fitted rules.
"""

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from committee_source import read, write
from mono_source import DOC, location, sources


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def require(test):
    if not test:
        raise ValueError("Direct source comparison failed")


def original():
    manifest = sources()
    for row in manifest:
        with location(row).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"])
    ref = pq.read_table(location(manifest[0])).to_pylist()
    ref = {
        digest(row["subset"] + "/" + row["id"]): row
        for row in ref
        if row["subset"] != "Ties"
    }
    selected = {
        r["rank"] for r in read(DOC / "votes/roster.csv") if r["status"] == "included"
    }
    keys = [r for r in manifest if r["rank"] in selected]
    index = {}
    compact = {}
    val = {}
    for part in ("pilot", "evaluation"):
        items = read(DOC / f"votes/{part}_index.csv")
        ids = read(DOC / f"votes/{part}_labels.csv")
        v = read(DOC / f"votes/{part}_votes.csv")
        require([r["id"] for r in items] == [r["id"] for r in ids])
        require([r["model"] for r in v] == [r["model"] for r in keys])
        index[part] = items
        compact[part] = np.array(
            [list(map(int, r["ordering"])) for r in v], dtype=np.int8
        ).reshape(len(keys), len(items), -1)
        val[part] = [int(r["reference"]) for r in ids]
    require(
        not (
            {r["group"] for r in index["pilot"]}
            & {r["group"] for r in index["evaluation"]}
        )
    )
    direct = np.zeros((len(index["evaluation"]), len(keys), 4), dtype=np.int8)
    stats = []
    for j, m in enumerate(keys):
        raw = json.loads(location(m).read_bytes())
        raw_ids = [
            digest(s + "/" + i) for s, i in zip(raw["subset"], raw["id"], strict=True)
        ]
        freq = Counter(raw_ids)
        pos = {h: k for k, h in enumerate(raw_ids) if freq[h] == 1}
        for phase, items in index.items():
            ties, strict_top, correct, checks = 0, 0, 0, 0
            for i, item in enumerate(items):
                record = ref[item["id"]]
                group = digest(" ".join(record["prompt"].split()))
                require(item["group"] == group and len(record["chosen"]) == 1)
                k = pos[item["id"]]
                scores = np.asarray(raw["scores"][k], dtype=float).reshape(4).tolist()
                require(all(np.isfinite(scores)))
                ans = [
                    " ".join(x.split()) for x in (record["chosen"] + record["rejected"])
                ]
                if scores.count(max(scores)) == 1:
                    strict_top += 1
                    require(raw["results"][k] == (scores[0] == max(scores)))
                priority = [digest(f"tie/{m['model']}/{group}/" + s) for s in ans]
                pair = list(zip(scores, priority, strict=True))
                keep = (
                    [0, 1 + int(digest("reject/" + group), 16) % 3]
                    if phase == "pilot"
                    else list(range(4))
                )
                order = sorted(keep, key=lambda a, ans=ans: digest("order/" + ans[a]))
                require(order[val[phase][i]] == 0)
                ties += int(len({scores[z] for z in keep}) != len(keep))
                for a in keep:
                    wins = sum(pair[a] > pair[b] for b in keep)
                    require(wins == compact[phase][j, i, order.index(a)])
                    if phase == "evaluation":
                        direct[i, j, a] = wins
                    if a == 0:
                        correct += wins
                    checks += 1
            stats.append(
                {
                    "rank": m["rank"],
                    "split": phase,
                    "rows": len(items),
                    "candidates": checks,
                    "ties": ties,
                    "unique_top_four": strict_top,
                    "preferred_wins": correct,
                    "comparisons": len(items) * (1 if phase == "pilot" else 3),
                }
            )
    return [r["id"] for r in index["evaluation"]], direct, stats


def decisions():
    """Independent ballot indexing. Leftmost bit is the first-ranked voter."""
    seats = list(combinations(range(5), 1)) + list(combinations(range(5), 2))
    actions = []
    rules = np.arange(1 << 15)
    for votes in product((0, 1), repeat=5):
        wins = sum(votes) >= 3
        minority = tuple(i for i, v in enumerate(votes) if v != wins)
        reverse = (rules >> seats.index(minority)) & 1 if minority else rules * 0
        actions.append(wins ^ reverse)
    return np.stack(actions, axis=1).astype(np.uint8)


def direct_tally(values, rules, table):
    """For each candidate count how many rivals it beats, in the original order."""
    unique, inverse = np.unique(rules, return_inverse=True)
    hist = (
        np.stack(
            [
                np.bincount(row, minlength=len(unique))
                for row in inverse.reshape(rules.shape)
            ]
        )
        / rules.shape[1]
    )
    # Build directed ballots for each answer versus each of its three rivals.
    ballot = np.zeros((len(values), 4, 3), dtype=np.uint8)
    for a in range(4):
        other = [b for b in range(4) if a != b]
        for j in range(5):
            ballot[:, a, :] *= 2
            ballot[:, a, :] += values[:, j, a, None] > values[:, j, other]
    selected = table[unique]
    count = (
        selected[:, ballot[:, :, 0]]
        + selected[:, ballot[:, :, 1]]
        + selected[:, ballot[:, :, 2]]
    )
    require(np.all(count.sum(axis=2) == 6))
    leaders = count == count.max(axis=2, keepdims=True)
    split_credit = leaders[:, :, 0] / leaders.sum(axis=2)
    return 100 * (hist @ count[:, :, 0]) / 3, 100 * (hist @ split_credit)


def run(directory, out):
    ids, direct, stats = original()
    meta = next(r for r in read(DOC / "decisions/masks.csv") if r["budget"] == "25")
    methods = ("monotone", "unrestricted")
    columns = [meta["methods"].split().index(name) for name in methods]
    full = np.load(directory / "25.npy", allow_pickle=False, mmap_mode="r")
    require(hashlib.sha256(full).hexdigest() == meta["sha256"])
    tables = ("results", "tournament")
    by_case, by_team = {}, {}
    for s in tables:
        data = read(DOC / s / "cases.csv")
        require([row["id"] for row in data] == ids)
        by_case[s] = np.array([[float(row[m]) for row in data] for m in methods])
        data = read(DOC / s / "teams.csv")
        by_team[s] = np.array([[float(row[m]) for row in data] for m in methods])
    truth = decisions()
    teams = list(combinations(range(direct.shape[1]), 5))
    require(len(teams) == len(full))
    means = np.zeros((2, len(methods), len(ids)))
    avg = np.zeros((2, len(methods), len(teams)))
    for j, team in enumerate(teams):
        pair, top = direct_tally(direct[:, team], full[j, columns], truth)
        for k, values in enumerate((pair, top)):
            means[k] += values / len(teams)
            avg[k, :, j] = values.mean(axis=1)
    rows = []
    for i, k in enumerate(tables):
        require(np.allclose(means[i], by_case[k], rtol=0, atol=1e-8))
        require(np.allclose(avg[i], by_team[k], rtol=0, atol=1e-8))
        for j, label in enumerate(methods):
            rows.append(
                {
                    "table": k,
                    "method": label,
                    "rows": len(ids),
                    "teams": len(teams),
                    "agreement_pct": means[i, j].mean(),
                    "max_case_gap_pp": abs(means[i, j] - by_case[k][j]).max(),
                    "max_team_gap_pp": abs(avg[i, j] - by_team[k][j]).max(),
                }
            )
    out.mkdir(parents=True)
    write(out / "judges.csv", stats)
    write(out / "direct.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("masks", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.masks, a.out)
