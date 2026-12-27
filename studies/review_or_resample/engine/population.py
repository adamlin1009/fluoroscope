"""Label-blind candidate selection. Offline only, prior to acquisition."""

from collections import defaultdict, Counter
from itertools import chain
import argparse

from binding import WORK, X, PILOT, W, NAMES, ALL, tokenizer, must
from common import lines, records, digest, put, json_read, encode, sha
from prompts import CHAT, CONTROL, content, WRITER
from slot_wire import LIMIT, ALTERNATE, encode_prompt
from studies.review_or_resample.leakage import audit
from studies.review_or_resample.adapters.stints import select

STAGE = WORK / "staging"
OUT = WORK / "screen"
TARGET = dict(zip(ALL, [2000, 2000, 800, 2000, 2000, 800], strict=True))
SEED = 730109


def rank(*parts):
    return sha(encode([SEED, *parts]))


def render(task, name):
    return content(task, writer=name in W)


def screen(rows):
    failures = defaultdict(list)
    counts = {r["id"]: {} for r in rows}
    must(len(counts) == len(rows), "duplicate IDs")
    for row in rows:
        if CONTROL.search(row["task"]) or any(x in row["task"] for x in ("\0", "\ufffd", "\u202c")):
            failures[row["id"]].append("control")
    for name in NAMES:
        tok = tokenizer(name)
        for i in range(0, len(rows), 96):
            chunk = rows[i : i + 96]
            rendered = [render(r["task"], name) for r in chunk]
            conversations = [[dict(role="user", content=s)] for s in rendered]
            ids = tok.apply_chat_template(conversations, **CHAT, return_dict=False)
            must(encode_prompt(tok, rendered[0]) == list(ids[0]), "batch formatting")
            alt = ids
            if name in W:
                changed = [
                    [dict(role="user", content=s.replace(WRITER, ALTERNATE, 1))] for s in rendered
                ]
                alt = tok.apply_chat_template(changed, **CHAT, return_dict=False)
            for row, one, two in zip(chunk, ids, alt, strict=True):
                rid = row["id"]
                size = max(len(one), len(two))
                counts[rid][name] = len(one)
                if size + (80 if name in W else 768) > LIMIT[name]:
                    failures[rid].append(name)
        print(name, len(failures), "excluded cases including alternatives", flush=True)
    return counts, failures


def inventory():
    source = {}
    links = []
    for c in ALL:
        d = STAGE / c
        source[c] = list(records(d / "inputs.jsonl"))
        if (d / "source_links.json").exists():
            links.extend(json_read(d / "source_links.json"))
    return source, links


def plan():
    source, links = inventory()
    alt = list(records(STAGE / "semtab/alternates.jsonl"))
    rows = list(chain(*source.values())) + alt
    sizes, fails = screen(rows)
    backups = defaultdict(list)
    for r in alt:
        if r["id"] not in fails:
            backups[r["group"]].append(r)
    swaps = 0
    for i, row in enumerate(source["semtab"]):
        if row["id"] in fails and backups[row["group"]]:
            source["semtab"][i] = backups[row["group"]][0]
            swaps += 1
    prior = list(chain(records(STAGE / "previous.jsonl"), records(STAGE / "excluded.jsonl")))
    check = audit(
        source, prior, prior_links=json_read(PILOT / "source_links.json"), extra_links=links
    )
    reduced = check.select(source)
    filtered = {c: [r for r in rs if r["id"] not in fails] for c, rs in reduced.items()}
    must(len(filtered["stints"]) == 2400, "Stints balance changed")
    info = {}
    for c in ALL:
        blank = [r for r in reduced[c] if r["id"] in fails]
        lines(OUT / f"{c}.jsonl", filtered[c])
        info[c] = dict(
            source=len(source[c]),
            unique=len(reduced[c]),
            failed_render=len(blank),
            by_reason=dict(Counter(k for r in blank for k in fails[r["id"]])),
            eligible=len(filtered[c]),
            cap=TARGET[c],
            ranked=digest(OUT / f"{c}.jsonl"),
        )
    put(OUT / "tokens.json", sizes)
    put(OUT / "overlap.json", check.sensitivity)
    audit_info = dict(
        tasks=info,
        alternates=swaps,
        overlap=check.summary,
        token_digest=digest(OUT / "tokens.json"),
        links=digest(OUT / "overlap.json"),
        tier_projections={},
    )
    for pct in (25, 50, 75, 100):
        eligible, _, _, _ = select_rows(pct)
        means = {
            m: round(sum(sizes[r["id"]][m] for r in eligible) / len(eligible), 3) for m in NAMES
        }
        audit_info["tier_projections"][str(pct)] = dict(
            groups=len(set(r["group"] for r in eligible)),
            inputs=len(eligible),
            phi=sum(r["phi"] for r in eligible),
            mean_prompt=means,
        )
    put(X / "checks/eligibility.json", audit_info)
    print(audit_info["tier_projections"], flush=True)


def select_rows(pct):
    must(pct in (25, 50, 75, 100), "Unauthorized tier")
    chosen = []
    routes = {}
    sizes = {}
    phi = {}
    for c in ALL:
        entries = list(records(OUT / f"{c}.jsonl"))
        n = TARGET[c] * pct // 100
        if c == "stints":
            take, routes = select(entries, json_read(STAGE / "stints/routes.json"), n)
            sample = {g for g, v in routes.items() if v["phi"]}
        else:
            take = entries[:n]
            sample = set(
                sorted((r["group"] for r in take), key=lambda g: rank("phi", c, g))[
                    : (len(take) + 2) // 4
                ]
            )
        sizes[c] = len({r["group"] for r in take})
        phi[c] = len(sample)
        for r in take:
            chosen.append(
                dict(
                    id=r["id"], group=r["group"], corpus=c, task=r["task"], phi=r["group"] in sample
                )
            )
    return chosen, routes, sizes, phi


def lock(pct):
    proof = json_read(X / "checks/eligibility.json")
    for c in ALL:
        must(proof["tasks"][c]["ranked"] == digest(OUT / f"{c}.jsonl"), "eligible ranking changed")
    selected, routes, sizes, phi = select_rows(pct)
    must(len(selected) == proof["tier_projections"][str(pct)]["inputs"], "selection changed")
    must(digest(OUT / "overlap.json") == proof["links"], "link change")
    from studies.review_or_resample.leakage import _Components

    parent = _Components(
        {r["group"] for r in selected}
        | {g for edge in json_read(OUT / "overlap.json") for g in edge}
    )
    for a, b in json_read(OUT / "overlap.json"):
        parent.join(a, b)
    groups = defaultdict(set)
    for r in selected:
        groups[parent.find(r["group"])].add(r["group"])
    connected = [[min(s), other] for s in groups.values() for other in sorted(s)[1:]]
    folder = WORK / "private/population"
    lines(folder / "roster.jsonl", selected)
    put(folder / "routes.json", routes)
    put(folder / "links.json", connected)
    docs = X / "manifests"
    public = [
        dict(
            item=rank("item-receipt", r["id"]),
            group=rank("source-receipt", r["group"]),
            corpus=r["corpus"],
            task_sha256=sha(r["task"]),
            phi=r["phi"],
        )
        for r in selected
    ]
    lines(docs / "roster.ndjson", sorted(public, key=lambda r: r["item"]))
    receipt = dict(
        tier=pct,
        seed=SEED,
        groups=sizes,
        phi=phi,
        inputs=len(selected),
        selected=digest(folder / "roster.jsonl"),
        routes=digest(folder / "routes.json"),
        links=digest(folder / "links.json"),
        linked_edges=len(connected),
        public=digest(docs / "roster.ndjson"),
        screen=digest(X / "checks/eligibility.json"),
    )
    put(docs / "selection.json", receipt)
    print(receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tier", type=int)
    args = p.parse_args()
    if args.tier is None:
        plan()
    else:
        lock(args.tier)
