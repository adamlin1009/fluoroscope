"""Development data boundary. Reads two existing, signed joins and verified Qwen drafts.

Never import the previous runners. In particular, a missing joined file must fail closed.
There is no command for opening a reference bank.
"""

import gzip
import hashlib
import json
from collections import Counter
from itertools import islice, permutations
from pathlib import Path

STUDIES = Path(__file__).resolve().parents[2]
PUBLIC = STUDIES / "draft_eval"
ROSTER = STUDIES / "drafts"
DATA = STUDIES.parent / "artifacts/reviewer"
DEVELOPMENT = DATA / "review_value/development"
SIZES = {"tabfact": 1700, "boolq": 1200}
SUMMARY = "22ad681951966555f43f8fada9f18f318f8716d34f91bb449a61af2b052f6373"
LINKS = "da6be73fdee598fdebdce30e86e2217ac67ab204beec554f694c734b6033118b"
JOB = "35e6e0c147cb78d4704d71d3d27fa92bf16770a04c3660d13a590b222ae5c76c"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return json.dumps(
        obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False
    )


def sha(obj):
    return hashlib.sha256(obj.encode() if isinstance(obj, str) else obj).hexdigest()


def checked(path, expected):
    with path.open("rb") as stream:
        payload = stream.read()
    require(sha(payload) == expected, "Development file changed")
    return payload


def trials(drafts, votes, label):
    """Return stratum, writer correctness and the six distributed decisions.

    The last tuple uses 0 = correct, 1 = wrong, 2 = deferred.
    """
    require(
        len(drafts) == len(votes) == 3
        and all(len(v) == 3 for v in votes)
        and type(label) is int
        and label in (0, 1)
        and all(
            v is None or (type(v) is int and v in (0, 1)) for line in [drafts, *votes] for v in line
        ),
        "Malformed development ballots",
    )
    if None in drafts:
        return "invalid", None, (2,) * 6
    outcomes = []
    for assignment in permutations(range(3)):
        panel = [votes[i][j] for i, j in enumerate(assignment)]
        outcomes.append(2 if None in panel else int((sum(panel) >= 2) != label))
    kind = "disputed" if len(set(drafts)) > 1 else "unanimous"
    return kind, int((sum(drafts) >= 2) == label), tuple(outcomes)


def components(groups, edges):
    """Include paths through filtered rows and any external nodes in the public link graph."""
    roots = {g: g for g in groups}

    def root(key):
        roots.setdefault(key, key)
        while key != roots[key]:
            roots[key] = roots[roots[key]]
            key = roots[key]
        return key

    for edge in edges:
        a, b = root(edge["left"]), root(edge["right"])
        roots[max(a, b)] = min(a, b)
    return {g: root(g) for g in groups}


def read_drafts(private, receipt):
    folder = private / "evaluation" / JOB / "qwen"
    verified = json.loads(checked(folder / "verified.json", receipt["receipt"]))
    note = json.loads(checked(folder / "complete.json", receipt["complete"]))
    require(
        verified["run"] == receipt["complete"]
        and note["complete"]
        and verified["items"] == sum(SIZES.values())
        and len(note["blocks"]) == receipt["blocks"],
        "Incomplete writer archive",
    )
    result = {}
    for i, digest in enumerate(note["blocks"]):
        raw = checked(folder / f"block-{i:03}.json.gz", digest)
        block = json.loads(gzip.decompress(raw))
        body = block["body"]
        require(
            sha(encode(body)) == block["hash"]
            and body["job"] == verified["job"]
            and body["index"] == i,
            "Writer block alignment",
        )
        for item in body["entries"]:  # exclude technical repeats
            uid = item["id"]
            calls = item["calls"]
            require(uid not in result and set(calls) == {"w0", "w1", "w2"}, "Writer slots")
            result[uid] = [calls[f"w{j}"] for j in range(3)]
    require(len(result) == verified["items"], "Missing Qwen responses")
    return result


def read_archive():
    """Return valid cases with a strict feature subrecord and separate labels for fitting."""
    private = DATA / "draft_eval/private"
    summary = json.loads(checked(PUBLIC / "results/summary.json", SUMMARY))
    access = summary["access"]
    joint = json.loads(checked(PUBLIC / "predictions/joint.json", access["log"]["predictions"]))
    checks = json.loads(checked(PUBLIC / "predictions/checks.json", joint["checks"]))
    writers = read_drafts(private, checks["charges"]["qwen"])
    edges = json.loads(checked(ROSTER / "source_links.json", LINKS))
    cases, counts, groups = [], {}, set()
    for corpus, n in SIZES.items():
        assigned = ROSTER / "results/v2" / f"{corpus}.proposed.jsonl"
        roster = checked(assigned, joint["rosters"][corpus]).splitlines()
        file = private / "joined" / f"{corpus}.jsonl"
        joined = checked(file, access["signed"][corpus]).splitlines()
        published = json.loads(
            checked(PUBLIC / "results" / f"{corpus}.json", summary["tasks"][corpus])
        )
        require(n == len(joined) == len(roster) == published["n"], "Wrong development size")
        frequencies = Counter()
        with (DATA / "drafts/inputs/future" / f"{corpus}.jsonl").open("rb") as stream:
            # Consume only the signed prefix. Hash every task against the original roster.
            for a, b, c in zip(roster, joined, islice(stream, n), strict=True):
                entry, row, source = map(json.loads, (a, b, c))
                uid, group = entry["id"], entry["group"]
                require(
                    uid == row["id"] == source["id"]
                    and group == row["group"] == source["group"]
                    and group not in groups
                    and entry["task_sha256"] == source["task_sha256"] == sha(source["task"]),
                    "Wrong development source",
                )
                groups.add(group)
                calls = writers.pop(uid)
                texts = [k["delivered"] for k in calls]
                drafts = row["drafts"]
                require(
                    drafts == [k["vote"] for k in calls]
                    and all((x is None) == (v is None) for x, v in zip(texts, drafts, strict=True)),
                    "Misaligned writer draft",
                )
                kind, correct, outcomes = trials(drafts, row["votes"], row["label"])
                sixths = tuple(outcomes.count(i) for i in range(3))
                frequencies[kind, correct, *sixths] += 1
                if correct is None:
                    continue
                cases.append(
                    dict(
                        group=group,
                        id=uid,
                        corpus=corpus,
                        inputs=dict(task=source["task"], texts=texts, drafts=drafts),
                        stratum=kind,
                        correct=correct,
                        assignments=outcomes,
                    )
                )
        expected = {
            (r["stratum"], r["writer_correct"], r["correct"], r["incorrect"], r["defer"]): r["n"]
            for r in published["adaptive_counts"]
        }
        require(dict(frequencies) == expected, "Published transition histogram mismatch")
        subset = [r for r in cases if r["corpus"] == corpus]
        errors = [r for r in subset if r["correct"] == 0]
        unanimous = sum(r["stratum"] == "unanimous" for r in errors)
        counts[corpus] = dict(
            n=n,
            valid=len(subset),
            disputed=sum(r["stratum"] == "disputed" for r in subset),
            errors=len(errors),
            unanimous_errors=unanimous,
            unanimous_fraction=unanimous / len(errors),
            matched_histogram_cells=len(frequencies),
        )
    require(not writers, "Unassigned writer blocks")
    roots = components(groups, edges)
    for row in cases:
        row["component"] = roots[row["group"]]
    totals = Counter(r["component"] for r in cases)
    counts["clusters"] = dict(
        all=len(set(roots.values())),
        valid=len(totals),
        largest=max(totals.values()),
        linked=sum(x > 1 for x in totals.values()),
    )
    return cases, counts


def targets(row):
    """Six probabilities, ordered correct/wrong/deferred after a right then wrong writer."""
    offset = 0 if row["correct"] else 3
    y = [0] * 6
    for assignment in row["assignments"]:
        y[offset + assignment] += 1
    require(sum(y) == 6, "One case must have exactly six assignments")
    return [count / 6 for count in y]
