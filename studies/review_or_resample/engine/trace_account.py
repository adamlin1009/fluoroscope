"""Label-free reconstruction of the workload represented by a bank of requests.

The dollar scenario allocates each model's measured generate() wall time in
proportion to scheduled service seconds within the same type of generation.
It excludes sentinel repeats, input shipment, cold starts and driver idle time.
The cash ledger separately includes all of those. No policy uses cost as a feature.
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from binding import W, BASE_PANEL, READERS, must
from prompts import VERDICT
from slot_wire import fingerprint
from common import sha

# USD per second at minimum requested resources. Never used as a dispatch ceiling.
HOT = 0.000553 + 2 * 0.0000131 + 24 * 0.00000222
COST_FIELDS = ("calls", "input", "output", "cached", "seconds", "usd")
NONE = dict.fromkeys(COST_FIELDS, 0)


def events(chain):
    for a, kind in zip(chain["attempts"], ("first", "retry"), strict=False):
        yield a, kind
    for i, a in enumerate(chain["extra"]):
        yield a, f"forced{i}"


def price(blocks):
    """One mean rate for each acquisition job and generation stage."""
    wall = Counter()
    service = Counter()
    tally = Counter()
    for block in blocks:
        qty = Counter()
        for wave in block["waves"]:
            n, t = wave["count"], wave["seconds"]
            must(type(n) is int and n > 0 and math.isfinite(t) and t > 0, "Invalid wave")
            qty[wave["kind"]] += n
            wall[wave["kind"]] += t
        for rec in block["entries"]:
            for c in rec["calls"].values():
                for a, k in events(c):
                    qty[k] -= 1
                    must(a["seconds"] > 0 and math.isfinite(a["seconds"]), "Invalid service time")
                    service[k] += a["seconds"]
                    tally[k] += 1
        must(set(qty.values()) == {0}, "Stage count mismatch")
    must(bool(service) and wall.keys() == service.keys(), "Absent pricing stages")
    rate = {k: HOT * wall[k] / s for k, s in service.items()}
    return dict(
        attempts=dict(tally),
        elapsed=dict(wall),
        service=dict(service),
        rate=rate,
        hot_usd=HOT * sum(wall.values()),
        price_s=HOT,
    )


def charged(chain, rate):
    if not chain:
        return NONE, NONE
    cost = NONE.copy()
    natural = None
    for a, k in events(chain):
        cost["calls"] += 1
        cost["input"] += a["input_tokens"]
        cost["output"] += a["output_tokens"]
        cost["cached"] += a["cached"]
        cost["seconds"] += a["seconds"]
        cost["usd"] += a["seconds"] * rate[k]
        if k in ("first", "retry"):
            natural = cost.copy()
    must(
        natural is not None and len(chain["attempts"]) + len(chain["extra"]) == cost["calls"],
        "Unbilled attempt",
    )
    return natural, cost if chain["extra"] else natural


def signature(c):
    """Repeat equality ignores reader seed and physical timing or cache availability."""
    return fingerprint(
        [
            c["vote"],
            c["second"],
            c["delivered"],
            c["layout"],
            [(k, a["input_hash"], a["output_ids"]) for a, k in events(c)],
        ]
    )


def status(c):
    """All counts here are mechanical properties of the outputs, never reference agreement."""
    fac = c["attempts"][0]
    ans = {s.upper() for s in VERDICT.findall(fac["text"])}
    return dict(
        chains=1,
        layout=int(c["layout"] is not None),
        retry=int(len(c["attempts"]) == 2),
        first_unparsed=int(fac["answer"] is None),
        first_empty=int(not fac["text"].strip()),
        first_contradictory_markers=int(len(ans) > 1),
        first_repeated_marker=int(len(VERDICT.findall(fac["text"])) > 1),
        original_invalid=int(c["vote"] is None),
        constrained=int(bool(c["extra"])),
        recovered_invalid=int(c["second"] is None),
        step_two=int(len(c["extra"]) == 2),
        first_length=int(not fac["eos"]),
        first_oov=int(fac["oov"]),
    )


@dataclass(slots=True)
class Observation:
    natural: int | None
    second: int | None
    cost: dict
    total: dict
    text_digest: str | None


def observe(c, rate):
    if c is None:
        return Observation(None, None, NONE, NONE, None)
    original, total = charged(c, rate)
    vote = c["vote"]
    must((vote is None) == (c["delivered"] is None), "Partial delivery")
    return Observation(
        vote, c["second"], original, total, sha(c["delivered"]) if vote is not None else None
    )


def classify(model, slot):
    if model in W:
        return slot if slot == "perturbed" else "writer"
    if slot == "blind":
        return slot
    if slot[0] == "anchor":
        return "fixed"
    return "review_" + slot[0]


class BlindAudit:
    def __init__(self, model, book):
        self.model = model
        self.book = book
        self.detail = defaultdict(Counter)
        self.totals = Counter()
        self.checks = Counter()
        self.repeats = {}

    def record(self, corpus, slot, c, *, tech_repeat=False):
        role = "technical_repeat" if tech_repeat else classify(self.model, slot)
        cell = self.detail[corpus + "/" + role]
        if c is None:
            cell["skipped"] += 1
            return observe(c, self.book["rate"])
        cell.update(status(c))
        for a, k in events(c):
            self.totals[a["clock"] + "_records"] += 1
            self.totals["oov"] += int(a["oov"])
            self.totals["length"] += int(not a["eos"] and not k.startswith("forced"))
            if not a["sample"]:
                key = (
                    k,
                    a["input_hash"],
                    tuple(x["output_ids"][0] for x in c["extra"][:1]) if k == "forced1" else (),
                )
                tokens = tuple(a["output_ids"])
                if key in self.repeats:
                    self.checks["repeated"] += 1
                    self.checks["mismatches"] += int(tokens != self.repeats[key])
                else:
                    self.repeats[key] = tokens
        o = observe(c, self.book["rate"])
        cell.update(o.total)
        self.totals.update(o.total)
        return o

    def release(self):
        must(
            math.isclose(self.totals["usd"], self.book["hot_usd"], abs_tol=1e-9),
            "Cost not conserved",
        )
        must(self.totals["calls"] == sum(self.book["attempts"].values()), "Missing cost")
        return dict(
            book=self.book,
            by_task=dict(self.detail),
            totals=dict(self.totals),
            checks=dict(self.checks),
        )


def build_writer(case, m, slots, forecast, probe):
    """Create a private, unlabelled decision row. Reader fields are bound later."""

    def template():
        return dict(
            reads=[],
            recovered=[],
            blind=[],
            blind_recovered=[],
            fourth=None,
            fourth_recovered=None,
            solo=None,
            solo_recovered=None,
        )

    must(m in W and case["id"] == forecast["id"] and len(slots) == 6, "Wrong writer")
    return dict(
        **template(),
        **forecast,
        corpus=case["corpus"],
        group=case["group"],
        writer=m,
        drafts=[a.natural for a in slots],
        perturbation=probe.natural,
        cost=dict(**template(), drafts=[a.cost for a in slots], perturbation=probe.cost),
    )


def add_reader(row, m, obs, phi):
    """One shared blind response per item. Always retain assignment probabilities."""
    must(m in READERS and "blind" in obs, "Reader slot missing")
    extra = m == "phi"
    if not extra:
        must(len(row["reads"]) == BASE_PANEL.index(m), "Panel order")
    blind = obs["blind"]
    for target, attr, blind_attr in [(row, "natural", "second"), (row["cost"], "cost", "total")]:
        if extra:
            target["solo"] = getattr(blind, attr)
            target["solo_recovered"] = getattr(blind, blind_attr)
        else:
            target["blind"].append(getattr(blind, attr))
            target["blind_recovered"].append(getattr(blind, blind_attr))
    if extra and not phi:
        must(len(obs) == 1, "Extra reader on unselected task")
        return
    reads = [obs[row["writer"], i] for i in range(6)]
    for v, r in zip(row["drafts"], reads, strict=True):
        must((v is None) == (r.cost["calls"] == 0), "Missing or surplus advised call")
    for target, attr, second in [(row, "natural", "second"), (row["cost"], "cost", "total")]:
        natural = [getattr(r, attr) for r in reads]
        recovered = [getattr(r, second) for r in reads]
        if extra:
            target["fourth"] = natural
            target["fourth_recovered"] = recovered
        else:
            target["reads"].append(natural)
            target["recovered"].append(recovered)
