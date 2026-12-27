"""Independent PA1 recount on the X1 release. No production scorer imports.

Run from the repository root, e.g. python -B studies/pairwise_audit/reviews/direct.py
--test. Omit --test to print the aggregate JSON. Each section reports unscaled
probabilities. On the split stage per screened input, a nontrigger contributes
no event, even to deferral. Only the full service defers invalid starts and
includes the common writer unanimities. For a single vote or the agreement-only
pair, U and W denote issuance and wrong issuance.

The original file uses YES = 1, NO = 0, unavailable = null. Keep these scalar
votes and position triples throughout. The only arrays in the bootstrap contain
already integrated source totals. No per-input information leaves run().
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PUBLIC = ROOT / "studies/review_or_resample"
PRIVATE = ROOT / "artifacts/reviewer/expansion/private"
TASKS = ("boolq", "ruletaker", "scitail", "semtab", "tabfact")
WRITERS = ("olmo", "qwen")
READERS = ("llama", "gemma", "mistral")
STARTS = tuple(combinations(range(6), 3))
UNIT = 54  # Common denominator of all assignment probabilities.
SEED = 1731301
ALL = tuple(product(range(3), repeat=3))
SHARED = tuple(a for a in ALL if len(set(a)) == 1)
DISTRIBUTED = tuple(a for a in ALL if len(set(a)) == 3)
A = SHARED + DISTRIBUTED
B = tuple(a for a in ALL if len(set(a)) == 2)


def direction(a):
    repeated = next(s for s in a if a.count(s) == 2)
    singleton = next(s for s in a if s != repeated)
    return (singleton - repeated) % 3


LAWS = {
    "A": A,
    "B": B,
    "B+": tuple(a for a in B if direction(a) == 1),
    "B-": tuple(a for a in B if direction(a) == 2),
    "iid": ALL,
    "shared": SHARED,
    "distributed": DISTRIBUTED,
}
ARMS = (
    *LAWS,
    *("copy_" + k for k in LAWS),
    *("blind_" + k for k in READERS),
    "blind_mix",
    "unaided",
    "gemma",
    "writer",
    "pair",
)


def check(test, message):
    if not test:
        raise ValueError(message)


def votes(grid, law):
    return tuple((grid[0][i], grid[1][j], grid[2][k]) for i, j, k in law)


def check_pairs(grid):
    for r, s in permutations(range(3), 2):
        target = Counter(product(grid[r], grid[s]))
        for key in ("A", "B+", "B-", "B"):
            observed = Counter((v[r], v[s]) for v in votes(grid, LAWS[key]))
            check(observed == (target + target if key == "B" else target), "pair mismatch")


def tally(ballots, label, agree_only=False):
    """Count correct majority, wrong majority, unanimous and wrong unanimous."""
    correct = wrong = unanimous = unsafe = 0
    for panel in ballots:
        if None in panel:
            continue
        same = len(set(panel)) == 1
        if agree_only and not same:
            continue
        right = panel.count(label) > len(panel) // 2
        correct += right
        wrong += not right
        unanimous += same
        unsafe += same and not right
    scale, extra = divmod(UNIT, len(ballots))
    check(extra == 0, "nonintegral ballot mass")
    return tuple(n * scale for n in (correct, wrong, unanimous, unsafe))


@lru_cache(maxsize=4096)
def panel(grid, label):
    check_pairs(grid)
    result = {k: tally(votes(grid, law), label) for k, law in LAWS.items()}
    if all(None not in row for row in grid):
        for x, y in (("A", "B"), ("B+", "B-")):
            c, _, u, w = result[x]
            d, _, v, z = result[y]
            check(u == v and c - d == 2 * (w - z), "binary reversal")
    return result


@lru_cache(maxsize=4096)
def controls(grid, blind, label):
    result = {}
    mixture = []
    for i, name in enumerate(READERS):
        fixed = grid[:i] + ((blind[i],) * 3,) + grid[i + 1 :]
        left, right = votes(fixed, A), votes(fixed, B)
        check(Counter(left + left) == Counter(right), "one-blind output law")
        result["blind_" + name] = tally(left, label)
        mixture.extend(left)
    result["blind_mix"] = tally(mixture, label)
    result["unaided"] = tally((blind,), label)
    result["gemma"] = tally(((blind[1],),), label)
    pair = [p for i, j in combinations(range(3), 2) for p in product(grid[i], grid[j])]
    result["pair"] = tally(pair, label, agree_only=True)
    return result


@lru_cache(maxsize=512)
def width(grid):
    """Sharp YES-majority width. Enumerate possible all-YES masses in ninths.

    Pair probabilities determine the other seven atoms affinely. All endpoints
    are in ninths. Each feasible law lifts by choosing a uniform slot of each
    indicated type independently in each row.
    """
    x, y, z = (row.count(1) for row in grid)
    possible = []
    for t in range(10):
        doubles = [x * y - t, y * z - t, z * x - t]
        singles = [r * (3 - s - u) + t for r, s, u in ((x, y, z), (y, x, z), (z, x, y))]
        none = 9 - sum(doubles) - sum(singles) - t
        if min(*doubles, *singles, none) >= 0:
            possible.append(t + sum(doubles))
    return (max(possible) - min(possible)) * (UNIT // 9)


def score_start(grid, drafts, blind, label):
    stats = dict(panel(grid, label))
    stats.update(controls(grid, blind, label))
    stats["writer"] = tally(((int(drafts.count(1) >= 2),),), label)
    for law, values in panel((drafts,) * 3, label).items():
        stats["copy_" + law] = values
    return stats


def movement(stats, grid):
    # For complete grids |delta correct| == |delta YES| for either label.
    delta = abs(stats["A"][0] - stats["B"][0])
    old = abs(stats["shared"][0] - stats["distributed"][0])
    cycle = abs(stats["B+"][0] - stats["B-"][0])
    copy = abs(stats["copy_A"][0] - stats["copy_B"][0])
    return {
        "absolute": delta,
        "moved": UNIT * (delta > 0),
        "old_missed": UNIT * (delta > 0 and old == 0),
        "old_absolute": old,
        "old_moved": UNIT * (old > 0),
        "cycle_absolute": cycle,
        "cycle_moved": UNIT * (cycle > 0),
        "copy_absolute": copy,
        "oracle_width": width(grid),
    }


def recount(row, book, recovered=False):
    """Add a six-slot writer bank to raw counts. Return focal mass and exposure."""
    label = row["label"]
    blind = tuple(row["blind_recovered" if recovered else "blind"])
    reads = row["recovered" if recovered else "reads"]
    focal = splits = 0
    for slots in STARTS:
        drafts = tuple(row["drafts"][i] for i in slots)
        if None in drafts:
            book["invalid"] += 1
            continue
        if len(set(drafts)) == 1:
            book["stop_correct" if drafts[0] == label else "stop_wrong"] += 1
            continue
        grid = tuple(tuple(reader[i] for i in slots) for reader in reads)
        stats = score_start(grid, drafts, blind, label)
        complete = all(None not in reader for reader in grid)
        if complete:
            book.update(movement(stats, grid))
        book["complete" if complete else "incomplete"] += 1
        for key, (c, e, u, w) in stats.items():
            book[complete, key, "correct"] += c
            book[complete, key, "wrong"] += e
            book[complete, key, "U"] += u
            book[complete, key, "W"] += w
        splits += 1
        focal += stats["A"][3] - stats["B"][3]
    return focal, splits


def ratio(x, y):
    return x / y if y else None


def section(book, stage):
    flags = {"complete": (True,), "incomplete": (False,)}.get(stage, (True, False))
    n = book["complete"] + book["incomplete"]
    stops = book["stop_correct"] + book["stop_wrong"]
    total = n + stops + book["invalid"]
    eligible = book[stage] if stage in ("complete", "incomplete") else n
    denom = UNIT * (total if stage in ("service", "screened") else eligible)
    arms = {}
    for key in ARMS:
        data = {m: sum(book[f, key, m] for f in flags) for m in ("correct", "wrong", "U", "W")}
        if stage == "service":
            data["correct"] += UNIT * book["stop_correct"]
            data["wrong"] += UNIT * book["stop_wrong"]
            data["U"] += UNIT * stops
            data["W"] += UNIT * book["stop_wrong"]
        data["issued"] = data["correct"] + data["wrong"]
        data["deferred"] = (denom if stage == "service" else eligible * UNIT) - data["issued"]
        arms[key] = {k: ratio(v, denom) for k, v in data.items()}
        arms[key]["risk"] = ratio(data["W"], data["U"])
    contrasts = {}
    for left, right in (("A", "B"), ("B+", "B-"), ("copy_A", "copy_B")):
        x, y = arms[left], arms[right]
        diff = {m: None if None in (x[m], y[m]) else x[m] - y[m] for m in x}
        diff["matched_W"] = None if diff["risk"] is None else min(x["U"], y["U"]) * diff["risk"]
        contrasts[left + "_minus_" + right] = diff
    return {"mass": ratio(denom, total * UNIT), "arms": arms, "contrasts": contrasts}


COUNT_FIELDS = ("complete", "incomplete", "invalid", "stop_correct", "stop_wrong")


def summarize(books, counts, tasks, writers):
    # Multiply task totals by a common integer divided by their source count.
    # Both writers share each task denominator and contribute equally.
    multiple = math.lcm(*(counts[t] for t in tasks))
    raw = Counter()
    raw_support = Counter()
    pooled = Counter()
    for t, w in product(tasks, writers):
        book = books[t, w]
        for k in COUNT_FIELDS:
            raw[k] += book[k]
        for k in ("moved", "old_moved", "old_missed", "cycle_moved"):
            raw_support[k] += book[k] // UNIT
        for k, v in book.items():
            pooled[k] += v * (multiple // counts[t])
    check(sum(raw.values()) == 20 * len(writers) * sum(counts[t] for t in tasks), "start count")
    total = sum(pooled[k] for k in COUNT_FIELDS)
    result = {
        "counts": dict(raw),
        "support": dict(raw_support),
        "exposure": {k: pooled[k] / total for k in COUNT_FIELDS},
        "movement": {k: ratio(pooled[k], UNIT * pooled["complete"]) for k in movement_names()},
    }
    for stage in ("complete", "incomplete", "split", "screened", "service"):
        result[stage] = section(pooled, stage)
    return result


def movement_names():
    return (
        "absolute",
        "moved",
        "old_missed",
        "old_absolute",
        "old_moved",
        "cycle_absolute",
        "cycle_moved",
        "copy_absolute",
        "oracle_width",
    )


def digest(path, expected):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, "SHA mismatch for " + path.name)
    return data


def receipt(kind, value):
    encoded = json.dumps(
        [730109, kind + "-receipt", value], separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def release():
    selection = json.loads((PUBLIC / "manifests/selection.json").read_bytes())
    manifest = json.loads((PUBLIC / "results/manifest.json").read_bytes())["join"]
    roster = digest(PUBLIC / "manifests/roster.ndjson", selection["public"])
    members = {
        r["item"]: (r["corpus"], r["group"])
        for r in map(json.loads, roster.splitlines())
        if r["corpus"] != "stints"
    }
    links = json.loads(digest(PRIVATE / "population/links.json", selection["links"]))
    scored = digest(PRIVATE / "joined/decisions.jsonl", manifest["files"]["decisions"])
    check(len(links) == selection["linked_edges"] and len(members) == 7647, "roster size")
    pairs = defaultdict(dict)
    for r in map(json.loads, scored.splitlines()):
        if r["corpus"] == "stints":
            continue
        check(r["corpus"] in TASKS and r["writer"] in WRITERS, "unknown stratum")
        check(
            members.get(receipt("item", r["id"])) == (r["corpus"], receipt("source", r["group"])),
            "roster mismatch",
        )
        check(len(r["drafts"]) == 6 and r["label"] in (0, 1), "writer shape")
        groups = [r["drafts"]]
        for name, blind in (("reads", "blind"), ("recovered", "blind_recovered")):
            check(
                len(r[name]) == len(r[blind]) == 3 and all(len(a) == 6 for a in r[name]),
                "reader shape",
            )
            groups.extend([r[blind], *r[name]])
        check(all(x in (0, 1, None) for g in groups for x in g), "invalid vote")
        for before, after in zip(
            [r["blind"], *r["reads"]], [r["blind_recovered"], *r["recovered"]], strict=True
        ):
            check(
                all(a is None or a == b for a, b in zip(before, after, strict=True)),
                "changed successful vote",
            )
        pair = pairs[r["group"]]
        check(r["writer"] not in pair, "duplicate source-writer")
        pair[r["writer"]] = {
            k: r[k]
            for k in (
                "corpus",
                "id",
                "label",
                "drafts",
                "reads",
                "blind",
                "recovered",
                "blind_recovered",
            )
        }
    check(len(pairs) == len(members), "source count")
    for pair in pairs.values():
        check(set(pair) == set(WRITERS), "unpaired source")
        for k in ("id", "corpus", "label", "blind", "blind_recovered"):
            check(pair["olmo"][k] == pair["qwen"][k], "source disagreement on " + k)
    counts = Counter(p["olmo"]["corpus"] for p in pairs.values())
    check(counts == {t: selection["groups"][t] for t in TASKS}, "task sizes")
    return pairs, links, counts


def components(pairs, links):
    graph = defaultdict(set)
    for a, b in links:
        graph[a].add(b)
        graph[b].add(a)
    check(graph.keys() <= pairs.keys(), "unrecognized link")
    clusters = defaultdict(list)
    visited = set()
    for g in sorted(pairs):
        if g in visited:
            continue
        todo = {g}
        group = []
        while todo:
            source = todo.pop()
            visited.add(source)
            group.append(source)
            todo.update(graph[source] - visited)
        tasks = {pairs[s]["olmo"]["corpus"] for s in group}
        check(len(tasks) == 1, "component crosses tasks")
        clusters[tasks.pop()].append(group)
    return clusters


def bootstrap(focal, clusters, reps, seed):
    """Independent paired bootstrap with explicit draws of source indices."""
    import numpy as np

    rng = np.random.default_rng(seed)
    totals = np.zeros((reps, 2))
    for task in TASKS:
        data = []
        for group in clusters[task]:
            diff, trigger = map(sum, zip(*(focal[g] for g in group), strict=True))
            data.append((diff, trigger, len(group)))
        values = np.asarray(data, dtype=np.int64)
        for start in range(0, reps, 128):
            size = min(128, reps - start)
            draws = rng.integers(len(data), size=(size, len(data)))
            sampled = values[draws].sum(axis=1)
            totals[start : start + size] += sampled[:, :2] / sampled[:, 2:]
    missing = int((totals[:, 1] == 0).sum())
    ci = None
    if not missing:
        estimates = totals[:, 0] / (UNIT * totals[:, 1])
        ci = np.quantile(estimates, [0.025, 0.975], method="linear").tolist()
    return {
        "seed": seed,
        "reps": reps,
        "undefined": missing,
        "interval": ci,
        "components": {t: len(clusters[t]) for t in TASKS},
    }


def run(reps=10000, seed=SEED):
    pairs, links, counts = release()
    clusters = components(pairs, links)
    sets = {"all": TASKS, **{t: (t,) for t in TASKS}}
    sets.update({"without_" + t: tuple(s for s in TASKS if s != t) for t in TASKS})
    writer_sets = {"both": WRITERS, "olmo": ("olmo",), "qwen": ("qwen",)}
    output = {}
    for channel in ("natural", "recovered"):
        books = defaultdict(Counter)
        focal = {}
        for source, pair in pairs.items():
            rows = [
                recount(r, books[r["corpus"], w], channel == "recovered") for w, r in pair.items()
            ]
            focal[source] = tuple(map(sum, zip(*rows, strict=True)))
        cells = {
            k + "/" + w: summarize(books, counts, tasks, writers)
            for k, tasks in sets.items()
            for w, writers in writer_sets.items()
        }
        output["cells" if channel == "natural" else channel] = cells
        if channel == "natural" and reps:
            output["bootstrap"] = bootstrap(focal, clusters, reps, seed)
    return output


def self_test():
    check_pairs((tuple(range(3)),) * 3)
    check(sorted(A + B) == sorted(ALL), "invalid support")
    drafts = (1, 1, 0)
    grid = (drafts,) * 3
    copy = score_start(grid, drafts, (0, 1, None), 1)
    check(copy["A"] == (48, 6, 18, 6) and copy["B"] == (36, 18, 18, 0), "copy")
    check(copy["blind_mistral"] == copy["unaided"] == (0, 0, 0, 0), "strict failure")
    check(copy["pair"] == (24, 6, 30, 6), "agreement pair")
    check(width(grid) == 12, "copy width")
    missed = ((0, 0, 1), (0, 0, 1), (0, 1, 0))
    report = movement(score_start(missed, drafts, drafts, 1), missed)
    check(report["old_missed"] == UNIT and report["absolute"] == 6, "missed")
    failed = ((1,) * 3, (1,) * 3, (1, None, 1))
    check(panel(failed, 0)["A"] == (0, 36, 36, 36), "retained failures")
    fixed = ((1,) * 3, (0,) * 3, (0,) * 3)
    check(width(fixed) == 0 and len(set(panel(fixed, 1).values())) == 1, "constant")
    fake = dict(label=1, drafts=[1, 1, 1, 0, None, None], reads=[[1] * 6] * 3, blind=[1] * 3)
    book = Counter()
    check(recount(fake, book) == (0, 3), "trigger")
    check(book["stop_correct"] == 1 and book["invalid"] == 16, "common actions")
    check(section(book, "screened")["arms"]["A"]["correct"] == 0.15, "screened")
    check(section(book, "service")["arms"]["A"]["deferred"] == 0.8, "service")
    check(section(book, "incomplete")["arms"]["A"]["risk"] is None, "undefined")
    # If all linked groups stay together, transitive chains collapse completely.
    fake_pairs = {g: {"olmo": {"corpus": "test"}} for g in "abcd"}
    linked = components(fake_pairs, [("a", "c"), ("b", "c")])
    check(sorted(map(len, linked["test"])) == [1, 3], "transitive links")
    # Different source counts and split rates require pooling before division.
    first, second = Counter(), Counter()
    first.update(complete=1, invalid=19)
    second.update(complete=6, invalid=34)
    first[True, "A", "W"] = UNIT
    first[True, "A", "wrong"] = first[True, "A", "U"] = UNIT
    second[True, "A", "correct"] = second[True, "A", "U"] = UNIT * 6
    pooled = summarize(
        {("x", "w"): first, ("y", "w"): second}, {"x": 1, "y": 2}, ("x", "y"), ("w",)
    )
    check(pooled["split"]["arms"]["A"]["risk"] == 0.25, "ratio of means")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Use invented fixtures only.")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    self_test()
    if not args.test:
        print(json.dumps(run(args.reps, args.seed), allow_nan=False))
