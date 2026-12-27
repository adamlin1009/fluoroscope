"""Offline scalar audit for paired terminal substitutions. Print aggregate numbers only."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations, product
import json
from math import comb
from pathlib import Path
import re
import sys

from studies.draft_visibility.archive import coded, load

ENGINE = Path(__file__).resolve().parents[2] / "review_or_resample" / "engine"
sys.path.insert(0, str(ENGINE))

import binding
import scheduling
from formatting import delivery
from prompts import CONTROL, FORMAT, READER, content
from slot_wire import encode_prompt, fingerprint, unpack


@dataclass(frozen=True)
class Draft:
    wire: bytes
    layout: str | None
    retry: bool
    raw: bool


def relative(vote, label):
    return 2 if vote is None else int(vote == label)


def deliveries(bank):
    tables = {}
    for corpus, ids in bank.ids.items():
        for w, source in bank.tables[corpus].writers.items():
            drafts, reads, _ = coded(source)
            for uid, d, r in zip(ids, drafts.tolist(), reads.tolist(), strict=True):
                tables[w, uid] = d, r, len(ids)
    wires = {}
    for w in binding.W:
        for uid, calls in scheduling.entries("evaluation", w):
            if uid not in bank.roster:
                continue
            group = []
            for i, expected in enumerate(tables[w, uid][0]):
                c = calls[f"w{i}"]
                attempts = c["attempts"]
                assert all(c[k] == v for k, v in delivery(attempts, True).items())
                assert relative(c["vote"], bank.truth[uid]) == expected
                t = c["delivered"]
                if t is None:
                    assert expected == 2
                    group.append(None)
                else:
                    group.append(
                        Draft(t.encode(), c["layout"], len(attempts) > 1, attempts[0]["text"] == t)
                    )
            wires[w, uid] = group
    assert wires.keys() == tables.keys()
    return tables, wires


def terminal(draft):
    # Only the literal uppercase vote can be removed. Every other byte is retained.
    match = re.fullmatch(rb"(.*\b)(YES|NO)([.!*\s]*)", draft.wire, flags=re.S)
    return match.groups() if match else None


def panel(a, b, c):
    return 2 if 2 in (a, b, c) else int(a + b + c >= 2)


def recount(bank, tables, wires, initial=None):
    """Use the parent design weights even when very few slots in a bank match."""
    raw, weighted, duplicate = Counter(), Counter(), Counter()
    matched = defaultdict(list)
    distinct = set()
    clusters = set()
    questions = set()
    strata = defaultdict(Counter)
    raw_sources = set()
    eligible_mass = 0
    for (w, uid), (d, r, n) in tables.items():
        if initial is not None and (w, uid) not in initial:
            continue
        texts = wires[w, uid]
        valid = [i for i, t in enumerate(texts) if t]
        for i, j in combinations(valid, 2):
            if texts[i].wire == texts[j].wire:
                duplicate["slot_pairs"] += 1
                duplicate["reader_pairs"] += 3
                duplicate["different"] += sum(row[i] != row[j] for row in r)
        wrong, right = [[i for i in valid if d[i] == side] for side in (0, 1)]
        a, b = len(wrong), len(right)
        if min(a, b) < 2:
            continue
        mass = (comb(a, 2) * b + comb(b, 2) * a) / n
        eligible_mass += mass
        weight = mass / (6 * a * b * (a - 1) * (b - 1))
        for i, j in product(wrong, right):
            x, y = terminal(texts[i]), terminal(texts[j])
            if x is None or y is None or x[0] != y[0] or x[2] != y[2]:
                continue
            assert x[1] != y[1]
            assert texts[i].wire == x[0] + x[1] and texts[j].wire == x[0] + y[1]
            if initial is not None:
                r = initial[w, uid]
            matched[w, uid].append((i, j))
            questions.add(uid)
            clusters.add(bank.clusters[bank.roster[uid]["group"]])
            distinct.update(((w, uid, i), (w, uid, j)))
            raw["terminal_draft_pairs"] += 1
            raw["bare_end"] += not x[2]
            raw["canonical"] += not x[2] and x[0].endswith(b"\nVERDICT ")
            raw["writer_layout"] += bool(texts[i].layout or texts[j].layout)
            raw["writer_retry"] += texts[i].retry or texts[j].retry
            raw["raw_identical_except_vote"] += texts[i].raw and texts[j].raw
            if texts[i].raw and texts[j].raw:
                raw_sources.add(bank.clusters[bank.roster[uid]["group"]])
            unchanged = texts[i].raw and texts[j].raw
            assert unchanged or texts[i].layout or texts[j].layout
            strata_here = ["raw" if unchanged else "layout", w]
            for f, low, high in permutations(range(3)):
                for u, v in product(wrong, right):
                    if u == i or v == j:
                        continue
                    p, q = [panel(r[low][u], r[high][v], r[f][z]) for z in (i, j)]
                    diff = 0 if 2 in (p, q) else q - p
                    flags = {
                        "pairs": 1,
                        "follow": diff == 1,
                        "oppose": diff == -1,
                        "net": diff,
                        "one_sided": (p == 2) != (q == 2),
                        "focal_net": 0 if 2 in (r[f][i], r[f][j]) else r[f][j] - r[f][i],
                        "pivotal": {r[low][u], r[high][v]} == {0, 1},
                    }
                    for key, value in flags.items():
                        raw[key] += value
                        weighted[key] += value * weight
                    for name in strata_here:
                        strata[name]["net"] += weight * diff
                        strata[name]["weight"] += weight
    raw.update(
        questions=len(questions),
        clusters=len(clusters),
        banks=len(matched),
        distinct_drafts=len(distinct),
    )
    layouts = Counter(wires[w, uid][i].layout or "none" for w, uid, i in distinct)
    raw["raw_sources"] = len(raw_sources)
    raw["retry_slots"] = sum(wires[w, uid][i].retry for w, uid, i in distinct)
    rates = {k: v / weighted["pairs"] for k, v in weighted.items()}
    breakdown = {
        k: {"net": v["net"] / v["weight"], "share": v["weight"] / weighted["pairs"]}
        for k, v in strata.items()
    }
    if initial is not None:
        print(
            json.dumps(
                dict(
                    no_reader_repairs=rates["net"],
                    raw_focal_no_reader_repairs=breakdown["raw"]["net"],
                ),
                indent=2,
            )
        )
        return
    rates["share"] = weighted["pairs"] / eligible_mass
    print(
        json.dumps(
            dict(
                raw=raw,
                weighted=rates,
                within_writer_duplicates=duplicate,
                layouts=layouts,
                breakdown=breakdown,
            ),
            indent=2,
        ),
        flush=True,
    )
    return matched


def token_span(left, right):
    start = 0
    while start < min(len(left), len(right)) and left[start] == right[start]:
        start += 1
    end = 0
    while end < min(len(left), len(right)) - start and left[-1 - end] == right[-1 - end]:
        end += 1
    return (len(left) - start - end, len(right) - start - end)


def trace(bank, tables, wires, matched):
    """Rebuild first-call tokens locally and compare all duplicate requests."""
    stats = Counter()
    duplicates = defaultdict(Counter)
    spans = Counter()
    initial = {k: [[2] * 6 for _ in range(3)] for k in matched}
    markers = re.compile(
        r"(?i)\b(?:ignore|disregard|instructions?|system prompt)\b|assistant:|anonymous advice:"
    )
    for index, model in enumerate(binding.BASE_PANEL):
        tok = binding.tokenizer(model)
        for uid, calls in scheduling.entries("evaluation", model):
            if uid not in bank.roster:
                continue
            case = bank.roster[uid]
            call_map = {
                slot: calls.get(f"a{k}") for k, slot in enumerate(scheduling.slots(case, {}, model))
            }
            groups = defaultdict(list)
            for (w, i), c in call_map.items():
                draft = wires[w, uid][i]
                if draft is None:
                    assert c is None
                    continue
                assert relative(c["vote"], bank.truth[uid]) == tables[w, uid][1][index][i]
                if (w, uid) in matched:
                    answer = c["attempts"][0]["answer"]
                    if answer is not None:
                        last = c["attempts"][0]["text"].strip().splitlines()[-1].replace("**", "")
                        vote = re.fullmatch(
                            r"\s*VERDICT(?:\s*:\s*|\s+)(YES|NO)[.!]?\s*", last, flags=re.I
                        )
                        assert vote and int(vote[1].upper() == "YES") == answer
                    initial[w, uid][index][i] = relative(answer, bank.truth[uid])
                groups[draft.wire].append((w, c))
            for duplicate in groups.values():
                for (w, c), (v, d) in combinations(duplicate, 2):
                    bucket = duplicates["within" if w == v else "between"]
                    first, other = c["attempts"][0], d["attempts"][0]
                    bucket["pairs"] += 1
                    bucket["hash_discordant"] += first["input_hash"] != other["input_hash"]
                    bucket["first_tokens_discordant"] += first["output_ids"] != other["output_ids"]
                    bucket["vote_discordant"] += c["vote"] != d["vote"]
                    bucket["second_discordant"] += c["second"] != d["second"]
            for w in binding.W:
                pairs = matched.get((w, uid), ())
                ids = {}
                for i in {k for pair in pairs for k in pair}:
                    c = call_map[w, i]
                    first = c["attempts"][0]
                    t = wires[w, uid][i].wire.decode()
                    message = (
                        READER
                        + "\n\n"
                        + case["task"]
                        + "\n\nAnonymous advice:\n"
                        + t
                        + "\n\n"
                        + FORMAT
                    )
                    assert message == content(case["task"], advice=(t,))
                    ids[i] = encode_prompt(tok, message)
                    assert first["input_hash"] == fingerprint(ids[i])
                    assert not first["sample"]
                    request = dict(ids=ids[i], sample=False, seed=first["seed"])
                    rebuilt = unpack(tok, model, request, first["output_ids"])
                    assert all(first[k] == v for k, v in rebuilt.items())
                    assert all(c[k] == v for k, v in delivery(c["attempts"], False).items())
                    stats["reconstructed"] += 1
                    stats["layout"] += c["layout"] is not None
                    stats["retry"] += len(c["attempts"]) > 1
                    stats["invalid"] += c["vote"] is None
                    stats["wire_control"] += CONTROL.search(t) is not None
                    stats["advice_special"] += bool(
                        set(tok.encode(t, add_special_tokens=False)).intersection(
                            tok.all_special_ids
                        )
                    )
                    stats["task_control"] += CONTROL.search(case["task"]) is not None
                    stats["advice_marker"] += markers.search(t) is not None
                    stats["task_marker"] += markers.search(case["task"]) is not None
                for i, j in pairs:
                    yes, no = (i, j) if terminal(wires[w, uid][i])[1] == b"YES" else (j, i)
                    length = token_span(ids[yes], ids[no])
                    spans[f"{model}_yes_{length[0]}_no_{length[1]}"] += 1
                    stats["pairs"] += 1
                    stats["one_token_changed"] += length == (1, 1)
                    stats["different_seed"] += (
                        call_map[w, i]["attempts"][0]["seed"]
                        != call_map[w, j]["attempts"][0]["seed"]
                    )
        print(model, "audited", flush=True)
    print(json.dumps(dict(prompts=stats, spans=spans, duplicates=duplicates), indent=2), flush=True)
    return initial


if __name__ == "__main__":
    archive = load()
    tables, wires = deliveries(archive)
    matched = recount(archive, tables, wires)
    initial = trace(archive, tables, wires, matched)
    recount(archive, tables, wires, initial)
