"""Offline dispatch. Only immutable task text, opaque request IDs and anonymous advice cross the wire."""

from collections import Counter
from functools import lru_cache

from binding import WORK, X, BASE_PANEL, NAMES, W, must
from common import json_read, records, digest, seed, put
from population import rank
from slot_wire import fingerprint

BANK = WORK / "private"
POP = BANK / "population"
MAN = X / "manifests"
ADDITIONAL = ("anchor", 0)


def population():
    doc = json_read(MAN / "selection.json")
    for key, file in (
        ("selected", "roster.jsonl"),
        ("routes", "routes.json"),
        ("links", "links.json"),
    ):
        must(doc[key] == digest(POP / file), "Population digest " + key)
    must(doc["public"] == digest(MAN / "roster.ndjson"), "Manifest digest")
    data = list(records(POP / "roster.jsonl"))
    must(len(data) == doc["inputs"] == len({r["id"] for r in data}), "Population count")
    pairs = json_read(POP / "routes.json")
    must({r["group"] for r in data if r["corpus"] == "stints"} == pairs.keys(), "Missing routes")
    groups = {}
    for r in data:
        if r["corpus"] == "stints":
            g = r["group"]
            groups.setdefault(g, set()).add(r["id"])
            must(r["phi"] == pairs[g]["phi"], "Subset differs across worlds")
    for g, ids_for_group in groups.items():
        must(
            len(ids_for_group) == 3 and pairs[g]["anchor"] in ids_for_group,
            "Wrong anchor or worlds",
        )
    return data, pairs


def construct_ids(data):
    """Give every stochastic draw its own seed, regardless of model or source."""
    identities = {m: {} for m in NAMES}
    used = set()
    counts = Counter()
    for m in NAMES:
        for case in sorted(data, key=lambda a: a["id"]):
            uid = case["id"]
            for counter in range(100):
                opaque = rank("wire", m, uid, counter)
                slots = {seed("draw", opaque, i) for i in range(6)} if m in W else set()
                if (m in W and len(slots) != 6) or used.intersection(slots):
                    continue
                used.update(slots)
                counts[m] += counter
                identities[m][uid] = opaque
                break
            else:
                raise RuntimeError("Seed space")
        must(len(data) == len(set(identities[m].values())), "Duplicate input")
    must(len(used) == 12 * len(data), "Seed collision")
    return identities, dict(counts)


@lru_cache(maxsize=1)
def _cached(roster_digest):
    return construct_ids(population()[0])


def ids(model):
    return _cached(digest(POP / "roster.jsonl"))[0][model]


def slots(case, routes, model):
    """List local (writer, draw) labels in this reader's randomized advice order."""
    if model == "phi" and not case["phi"]:
        return []
    must(model in (*BASE_PANEL, "phi"), "Unknown reader")
    pairs = [(w, i) for w in W for i in range(6)]
    # One unmarked extra slot in every world. In the anchor it is only a
    # technical repeat. Readers cannot see the length or one another's requests.
    if model in BASE_PANEL and case["corpus"] == "stints":
        pairs.append(ADDITIONAL)
    return sorted(pairs, key=lambda pair: rank("advice", model, case["id"], *pair))


def render(case, routes, model, tid, deliveries=None):
    payload = {"id": tid, "task": case["task"]}
    if model not in W:
        advice = []
        for w, i in slots(case, routes, model):
            if (w, i) == ADDITIONAL:
                key = ("qwen", routes[case["group"]]["anchor"])
            else:
                key = (w, case["id"])
            advice.append(deliveries[key][i])
        payload.update(advice=advice)
    return payload


def requests(data, routes, model, ident, deliveries=None):
    return sorted(
        [render(r, routes, model, ident[r["id"]], deliveries) for r in data],
        key=lambda row: row["id"],
    )


def receipt():
    data, routes = population()
    ident, skips = construct_ids(data)
    doc = dict(
        version=2,
        seeds=len(data) * 12,
        rehashed=skips,
        model_order={m: fingerprint(sorted(ident[m].items())) for m in NAMES},
        writer_inputs={m: fingerprint(requests(data, routes, m, ident[m])) for m in W},
        reader_slots={
            m: fingerprint([slots(r, routes, m) for r in data]) for m in NAMES if m not in W
        },
    )
    return doc


def entries(part, m):
    """Read complete verified blocks with exact correspondence back to local IDs."""
    from acquire import blocks

    lookup = {v: k for k, v in ids(m).items()}
    for block in blocks(part, m):
        for rec in block["entries"]:
            yield lookup.pop(rec["id"]), rec["calls"]
    must(not lookup, "Skipped entries")


def load_deliveries():
    return {
        (w, uid): [calls[f"w{i}"]["delivered"] for i in range(6)]
        for w in W
        for uid, calls in entries("evaluation", w)
    }


def inputs(part, model):
    data, routes = population()
    must(part == "evaluation" or (part == "probe" and model in W), "Acquisition part")
    if part == "probe" or model not in W:
        from forecast import check, PROOF
        from commitment import published

        published(PROOF)
        check()
    bank = None if model in W else load_deliveries()
    rows = requests(data, routes, model, ids(model), bank)
    if model in W:
        must(
            fingerprint(rows) == json_read(MAN / "scheduling.json")["writer_inputs"][model],
            "Writer schedule",
        )
    return rows


if __name__ == "__main__":
    doc = receipt()
    put(MAN / "scheduling.json", doc)
    print(doc["seeds"], "distinct draw seeds", doc["rehashed"], "re-keyings")
