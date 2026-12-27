"""Rebuild the two training reserves in an isolated process. No prediction or pilot keys.

Run from the repository root with `python -m studies.review_or_resample.adapters.reserve`.
Only this ingestion process handles the upstream training answers. It never opens an
earlier reference bank. The ranking, historical screens and text audit use inputs only.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import runpy
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

PILOT = Path("studies/drafts")
EVALUATION = Path("studies/draft_eval")
CACHE = Path("artifacts/reviewer/drafts")
WORK = Path("artifacts/reviewer/expansion")
PREFIX = {"tabfact": 1700, "boolq": 1200}
PILOTS = tuple(f"pilot-{i}" for i in range(4))
BANNED = {"tabfact": {}, "boolq": {2892: 1431, 3541: 995}}
JOINT = "25354c6cf2f80b00b597d2123da38b6875e31dd18536721acd58af413e52ea3d"
CSV_SHA = {
    "tabfact": "73d91674979330ab4eafb58f1bab784c558e6a9ff5974dabcfaa9b09e8bdf0b5",
    "boolq": "34ffb1ab2cf56366d36d64a7647fd9c8c0db0f19073d562160ae2699d8fae9ad",
}
INVENTORY_SHA = "e7d7f8278ee610a6c9392e5896edd312452189c436c941555d5c5b52c0f3a9dd"
SCREEN_SHA = "f8a1e0eb23c5191d093b40535e1c380afb70d0380c565d7ff7345732e5bc8f19"
HELM_SHA = "41009351245f309e1e1502201007eff830907febfc46c684c945ef380b141841"
TAB = "2ab782ba42b5808076ac91fec846473aa5315a79"
BOOL = "35b264d03638db9f4ce671b711558bf7ff0f80d5"
TABLE = "\nTable (first row is the header, # separates columns):\n"
PASSAGE = "\nPassage: "
# Source metadata in examples printed by the two upstream format READMEs.
EXAMPLE_PAGE = "dcc0f59f83fa0f7861a3da118d31a76fb03eccc732e78affeee0fd8cd0908281"
EXAMPLE_ARTICLE = "eceb1f17f8b0591164adc64343400bc7f3f2ecf112fb6c8f6047c03b33c8de11"
EXAMPLE_PASSAGE = "de0c6d11dc6acd4de158ea7fff1a9c8656a2a8a68cfe56978c03e1e9e7575da1"
EXAMPLE_QUERY = "b75dd6f20b783a3b1ba1da1cc4291646fe090f556af81fc141831907d3f924b8"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def jsonl(rows):
    return b"".join(encoded(row) + b"\n" for row in rows)


def digest(path):
    require(not path.is_symlink(), "Unexpected symlink")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(path, expected):
    require(digest(path) == expected, f"Changed source file {path.name}")
    return path


def write_once(path, raw):
    """Publish private files atomically. Never overwrite a changed output on replay."""
    path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            verified(path, sha(raw))


def candidate_ranks(path, roster, start, excluded, expected=None):
    """The CSV is an exact projection of the unused suffix, with two declared gaps."""
    require(0 <= start <= len(roster), "Prefix outside reserve")
    require(all(start <= i < len(roster) for i in excluded), "Exclusion outside reserve")
    ranks = [i for i in range(start, len(roster)) if i not in excluded]
    if path is None:
        # Public replay from ID commitments. Require the same supplied byte digest.
        require(expected is not None, "Missing candidate commitment")
        lines = [f"{i},{roster[i]['id']},{roster[i]['group']}\n" for i in ranks]
        raw = ("zero_based_rank,id,group\n" + "".join(lines)).encode()
    else:
        raw = path.read_bytes()
    if expected is not None:
        require(sha(raw) == expected, "Changed source CSV")
    with io.StringIO(raw.decode(), newline="") as stream:
        reader = csv.reader(stream, strict=True)
        require(next(reader, None) == ["zero_based_rank", "id", "group"], "CSV fields")
        for fields, i in zip(reader, ranks, strict=True):
            row = roster[i]
            require(fields == [str(i), row["id"], row["group"]], "CSV rank, ID or group")
    return ranks


def anchored_plan(proposal):
    """Validate the public hash chain, intake order and every candidate without answers."""
    joint = json.loads(verified(EVALUATION / "predictions/joint.json", JOINT).read_bytes())
    path = verified(EVALUATION / "frozen.json", joint["freeze"])
    lock = json.loads(path.read_bytes())["frozen"]
    require(lock["sizes"] == PREFIX and joint["rosters"] == lock["rosters"], "Prior sizes")
    seal = verified(PILOT / "frozen/v2.json", lock["pilot_seal"])
    files = json.loads(seal.read_bytes())["files"]
    for name in (
        "common.py",
        "prompts.py",
        "sources.py",
        "source_check.py",
        "intake.json",
        "source_links.json",
        "source_check.json",
    ):
        verified(PILOT / name, files[name])
    intake = json.loads((PILOT / "intake.json").read_bytes())
    links = json.loads((PILOT / "source_links.json").read_bytes())
    ids, groups, rosters, candidates = set(), set(), {}, {}
    for corpus, used in PREFIX.items():
        order = []
        for split in (*PILOTS, "future"):
            name = f"{split}/{corpus}.jsonl"
            info = intake["splits"][name]
            path = verified(PILOT / "rosters" / name, files["rosters/" + name])
            verified(path, info["roster_sha256"])
            old = CACHE / "inputs" / name
            if old.exists():
                verified(old, info["inputs_sha256"])
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            require(len(rows) == info["items"] == (4000 if split == "future" else 192), "Size")
            for row in rows:
                uid, gid = row["id"], row["group"]
                require(set(row) == {"id", "group", "task_sha256"}, "Unexpected roster fields")
                require(uid not in ids and gid not in groups, "Repeated source or item")
                ids.add(uid)
                groups.add(gid)
                order.append(sha(encoded([20261226, "group", corpus, gid])))
            rosters[name] = rows
        require(order == sorted(order), "Original source ranks changed")
        reserve = rosters[f"future/{corpus}.jsonl"]
        proposed = verified(PILOT / f"results/v2/{corpus}.proposed.jsonl", lock["rosters"][corpus])
        require(proposed.read_bytes() == jsonl(reserve[:used]), "Evaluated prefix changed")
        require(joint["predictions"][corpus]["n"] == used, "Joint count changed")
        pairs = {frozenset((e["left"], e["right"])) for e in links}
        for i, j in BANNED[corpus].items():
            pair = frozenset((reserve[i]["group"], reserve[j]["group"]))
            require(pair in pairs and j < i, "Missing original source link")
        csv_path = None if proposal is None else proposal / f"{corpus}_candidates.csv"
        candidates[corpus] = candidate_ranks(
            csv_path, reserve, used, BANNED[corpus], CSV_SHA[corpus]
        )
    require(len(groups) == 9536 and set(rosters) == set(intake["splits"]), "Split coverage")
    return intake, rosters, candidates, links


def legacy_sources(docs):
    """Recreate a prior lexical screen and project only passage hashes from public HELM."""
    path = verified(Path("scripts/tabfact_inventory.py"), INVENTORY_SHA)
    screen = runpy.run_path(str(path))["_screens"]
    eligible = {
        d["uri"]
        for d in docs
        if d["corpus"] == "tabfact" and any("single_text_rhs" in screen(q) for _, q in d["items"])
    }
    tables = sorted(eligible, key=lambda k: sha(("forward-1/" + k).encode()))[:24]
    require(len(eligible) == 2065, "Lexical inventory changed")
    require(sha(("\n".join(tables) + "\n").encode()) == SCREEN_SHA, "Prior 24 tables changed")
    path = verified(Path("docs/research/committee/votes/boolq_items.csv"), HELM_SHA)
    with path.open(newline="", encoding="utf-8") as stream:
        clusters = [row["cluster_sha256"] for row in csv.DictReader(stream)]
    require(len(clusters) == 1000, "Prior passage inventory changed")
    return set(tables), set(clusters)


def normalized_hash(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return sha(" ".join(re.findall(r"[^\W_]+", normalized)).encode())


def blocked_groups(components, tables, passages):
    """Block every member of an exposed component, even if its chosen item differs."""
    pages = {k.split("-")[1] for k in tables}
    blocked = {}
    for component in components:
        reasons = set()
        for doc in component:
            if doc["corpus"] == "tabfact":
                if doc["uri"] in tables:
                    reasons.add("earlier_table")
                if doc["page"] in pages:
                    reasons.add("earlier_page")
                if sha(doc["page"].encode()) == EXAMPLE_PAGE:
                    reasons.add("format_example")
            elif doc["corpus"] == "boolq":
                if sha(doc["body"].encode()) in passages:
                    reasons.add("earlier_passage")
                if (
                    normalized_hash(doc["title"]) == EXAMPLE_ARTICLE
                    or normalized_hash(doc["body"]) == EXAMPLE_PASSAGE
                    or any(normalized_hash(q) == EXAMPLE_QUERY for _, q in doc["items"])
                ):
                    reasons.add("format_example")
            else:
                raise ValueError("Unexpected corpus in historical intake")
        if reasons:
            gid = sha(encoded(sorted((d["corpus"], d["uri"]) for d in component)))
            blocked[gid] = reasons
    return blocked


def projection(corpus, row, document, source, render):
    """Use complete original text, with no task-specific metadata or hints."""
    require(document["corpus"] == corpus and row["uri"] == document["uri"], "Source mismatch")
    block = source(document)
    query = dict(document["items"])[row["id"]]
    task = render(corpus, block, query)
    require(task == row["task"] and sha(task.encode()) == row["task_sha256"], "Rendering")
    require(
        block.endswith((TABLE if corpus == "tabfact" else PASSAGE) + document["body"]),
        "Missing or shortened source",
    )
    return {
        "id": row["id"],
        "group": row["group"],
        "corpus": corpus,
        "task": task,
        "source": block,
        "query": query,
    }


def validate_links(groups, split_names, bodies, links, checker):
    """Recompute all 45,462,880 pairs, with the original literal five-gram method."""
    hits = []
    stats = checker.describe(split_names, bodies, hits)
    earlier = json.loads((PILOT / "source_check.json").read_bytes())
    require(all(earlier[k] == v for k, v in stats.items()), "Original overlap counts changed")
    recovered = []
    for hit in hits:
        i, j = hit.pop("i"), hit.pop("j")
        recovered.append(
            dict(
                left=groups[i],
                right=groups[j],
                left_split=split_names[i],
                right_split=split_names[j],
                **hit,
            )
        )
    require(
        sorted(recovered, key=lambda x: (x["left"], x["right"])) == links,
        "Original source links changed",
    )
    return stats


def rebuild(docs, intake, rosters, links, sources, checker):
    """Reproduce every group, item, rendered task and prior exclusion from unlabeled inputs."""
    tables, passages = legacy_sources(docs)
    clean = [
        d
        for d in docs
        if d["corpus"] != "tabfact" or sources.normalize(d["title"]) not in ("", "none")
    ]
    selected, report = sources.sample(clean)
    require(all(intake["report"][k] == v for k, v in report.items()), "Intake counts changed")
    components, _ = sources.components(clean)
    blocked = blocked_groups(components, tables, passages)
    by_source = {(d["corpus"], d["uri"]): d for d in clean}
    rebuilt = {
        f"{s}/{c}.jsonl": rows
        for c, bank in selected.items()
        for s, rows in sources.split(bank).items()
    }
    staged, names, bodies, groups = {}, [], [], []
    for name in sorted(rosters):
        corpus = Path(name).stem
        rows = rebuilt[name]
        require(sources.roster(rows) == rosters[name], "Reranked groups differ from original")
        require(sha(jsonl(rows)) == intake["splits"][name]["inputs_sha256"], "Input hash")
        staged[name] = []
        for row in rows:
            doc = by_source[corpus, row["uri"]]
            staged[name].append(projection(corpus, row, doc, sources.source, sources.render_task))
            names.append(name.removesuffix(".jsonl"))
            bodies.append(doc["body"])
            groups.append(row["group"])
    stats = validate_links(groups, names, bodies, links, checker)
    return staged, blocked, stats


def partition(rows, candidates, blocked, linked):
    """Preserve order without backfilling the removed groups from another source."""
    retained, removed, reasons = [], [], Counter()
    for i in candidates:
        row = rows[i]
        if row["group"] in blocked:
            removed.append(row)
            reasons.update(blocked[row["group"]])
        else:
            retained.append(row)
    require(not any(r["group"] in linked for r in retained), "Residual historical link")
    return retained, removed, dict(reasons)


def key_bytes(rows, answers):
    entries = []
    for row in rows:
        value = answers[row["id"]]
        require(type(value) is int and value in (0, 1), "Invalid binary reference")
        entries.append({"id": row["id"], "label": value})
    return jsonl(entries)


def ingest(proposal, source_root, output):
    """Only this short-lived, isolated process may read the raw training releases."""
    require(sys.flags.isolated and sys.dont_write_bytecode and __debug__, "Use -I -B without -O")
    os.umask(0o077)
    intake, rosters, candidates, links = anchored_plan(proposal)
    sys.path.insert(0, str(PILOT.resolve()))
    import source_check
    import sources

    sources.ROOT = source_root
    docs, labels, origin = sources.ingest()
    require(
        origin == intake["origin"] and (sources.TAB, sources.BOOL) == (TAB, BOOL),
        "Upstream revision or training digest mismatch",
    )
    # Discard every non-reserve answer before any grouping or overlap checks.
    answers = {r["id"]: labels[r["id"]] for c in PREFIX for r in rosters[f"future/{c}.jsonl"]}
    del labels
    for corpus in PREFIX:
        name = f"future/{corpus}.jsonl"
        require(
            sha(key_bytes(rosters[name], answers)) == intake["splits"][name]["keys_sha256"],
            "Regenerated reserve reference digest mismatch",
        )
    staged, blocked, stats = rebuild(docs, intake, rosters, links, sources, source_check)
    linked = {e[k] for e in links for k in ("left", "right")}
    previous, excluded, retained = [], [], {}
    audits = {}
    for corpus, used in PREFIX.items():
        name = f"future/{corpus}.jsonl"
        rows = staged[name]
        previous.extend(row for split in PILOTS for row in staged[f"{split}/{corpus}.jsonl"])
        previous.extend(rows[:used])
        excluded.extend(rows[i] for i in BANNED[corpus])
        # The earlier unused endpoint (BoolQ 1431) remains eligible. The later
        # endpoint is excluded already, so no linked pair survives in the bank.
        remaining = linked - {rows[j]["group"] for j in BANNED[corpus].values()}
        kept, extra, reasons = partition(rows, candidates[corpus], blocked, remaining)
        retained[corpus] = kept
        excluded.extend(extra)
        audits[corpus] = {
            "corpus": corpus,
            "split": "train",
            "upstream": TAB if corpus == "tabfact" else BOOL,
            "joint_sha256": JOINT,
            "candidates_sha256": CSV_SHA[corpus],
            "reserve_sha256": intake["splits"][name]["roster_sha256"],
            "original_intake_sha256": digest(PILOT / "intake.json"),
            "source_links_sha256": digest(PILOT / "source_links.json"),
            "historical_comparisons": stats["all_pairs"],
            "historical_links": len(links),
            "reserve": len(rows),
            "prior_evaluation": used,
            "pilot_blocks": [192] * 4,
            "linked_ranks_excluded": sorted(BANNED[corpus]),
            "candidates": len(candidates[corpus]),
            "earlier_screen_groups_excluded": len(extra),
            "overlapping_reasons": reasons,
            "prior_inventory_sha256": SCREEN_SHA if corpus == "tabfact" else HELM_SHA,
            "staged": len(kept),
            "download_sha256": {
                fn: digest(source_root / fn)
                for fn in (
                    ("tabfact.zip", "tree.json")
                    if corpus == "tabfact"
                    else ("boolq.jsonl", "boolq.parquet", "checksums.tsv")
                )
            },
        }
    all_rows = previous + excluded + [r for rows in retained.values() for r in rows]
    require(len(previous) == 4436 and len(all_rows) == 9536, "Incomplete history")
    for key in ("id", "group"):
        require(len({r[key] for r in all_rows}) == len(all_rows), "Overlap after filtering")
    stage = output / "staging"
    for corpus, rows in retained.items():
        inputs = jsonl(rows)
        keys = key_bytes(rows, answers)
        audits[corpus].update(
            inputs_sha256=sha(inputs),
            keys_sha256=sha(keys),
            previous_sha256=sha(jsonl(previous)),
            excluded_sha256=sha(jsonl(excluded)),
        )
        write_once(output / "keys" / f"{corpus}.jsonl", keys)
        write_once(stage / corpus / "inputs.jsonl", inputs)
        write_once(
            stage / corpus / "audit.json",
            json.dumps(audits[corpus], indent=2, sort_keys=True).encode() + b"\n",
        )
    write_once(stage / "previous.jsonl", jsonl(previous))
    write_once(stage / "excluded.jsonl", jsonl(excluded))
    print(
        json.dumps(
            {
                "previous": len(previous),
                "excluded": len(excluded),
                "staged": {k: len(v) for k, v in retained.items()},
            },
            sort_keys=True,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roster = parser.add_mutually_exclusive_group()
    roster.add_argument("--proposal", type=Path, default=WORK / "proposal/fluoroscope_expansion")
    roster.add_argument(
        "--derive-candidates",
        action="store_true",
        help="Reconstruct both supplied CSVs from public rosters and verify the same hashes.",
    )
    parser.add_argument("--sources", type=Path, default=CACHE / "sources")
    parser.add_argument("--output", type=Path, default=WORK)
    args = parser.parse_args()
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        # The pilot modules have flat imports. Never add them to the caller's search path.
        subprocess.run([sys.executable, "-I", "-B", __file__, *sys.argv[1:]], check=True)
    else:
        ingest(None if args.derive_candidates else args.proposal, args.sources, args.output)


if __name__ == "__main__":
    main()
