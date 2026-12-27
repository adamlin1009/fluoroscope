"""Single local evaluation boundary. No archive or pilot keys are used."""

import json
import re
from collections import Counter

from binding import W, NAMES, WORK, ALL, must
from common import digest, json_read, lines, now, put, records
from slot_wire import fingerprint
import commitment
import prejoin
import scheduling as schedule

PUBLIC = prejoin.PUBLIC
DECISION = PUBLIC / "audit.md"
JOIN = schedule.BANK / "joined"
TOTALS = ("decisions", "stints_pairs")
JOIN_FILE = JOIN / "release.json"
IDENT = re.compile(rb'"id"\s*:\s*("(?:[^"\\]|\\.)*")')


def reviewed(online=True):
    """Validate the dated decision, software, forecast, bank, roster and every projection."""
    seal = prejoin.verify(online)
    if online:
        commitment.published(DECISION)
    report = DECISION.read_text()
    must(
        digest(prejoin.JOINT) in report
        and digest(PUBLIC / "technical.json") in report
        and report.splitlines()[0] == "Proceed with the full unchanged roster."
        and report.count("Proceed with the full unchanged roster.") == 1,
        "Missing technical clearance",
    )
    summary = json_read(PUBLIC / "technical.json")
    for k in summary["over_one_percent"]:
        must(k in report.splitlines(), "High-missingness cell not reviewed")
    for m in NAMES:
        checks = summary["work"]["evaluation_" + m]["checks"]
        must(
            checks.get("mismatches", 0) == 0
            or m + " repeat discrepancies reviewed" in report.splitlines(),
            "Unreviewed greedy discrepancies",
        )
    spec = commitment.verify(online=False)
    must(
        set(spec["references"]) == set((*ALL, "stints_pairs"))
        and commitment.references() == spec["references"],
        "Reference bank changed",
    )
    return dict(study=fingerprint(spec), predictions=fingerprint(seal), audit=digest(DECISION))


def selected(path, wanted, fields):
    """Only deserialize rows whose opaque identifiers occur in the locked roster."""
    out = {}
    with path.open("rb") as f:
        for line in f:
            match = IDENT.findall(line)
            must(len(match) == 1, "Reference identifier")
            uid = json.loads(match[0])
            if uid not in wanted:
                continue
            row = json.loads(line)
            must(
                row["id"] == uid
                and uid not in out
                and set(row) == fields
                and type(row["label"]) is int
                and row["label"] in (0, 1),
                "Key schema",
            )
            out[uid] = row
    must(out.keys() == wanted, "Missing locked reference")
    return out


def combine(data, routes, decision_rows, refs, paired):
    """Pure join for the release and fabricated rehearsals."""
    index = {r["id"]: r for r in data}
    must(len(index) == len(data) and set(index) == set(refs), "Roster mismatch")
    worlds = {r["id"] for r in data if r["corpus"] == "stints"}
    must(set(paired) == worlds, "Wrong set of synthetic items")
    roles = Counter()
    for uid, r in paired.items():
        g = r["group"]
        must(
            g == index[uid]["group"]
            and r["label"] == refs[uid]["label"]
            and ((routes[g]["anchor"] == uid) == (r["role"] == "anchor")),
            "Different synthetic mapping",
        )
        roles[g, r["role"]] += 1
    must(
        roles == Counter((g, s) for g in routes for s in ("anchor", "flip", "sham")),
        "Missing world",
    )
    outstanding = {(w, i) for w in W for i in index}
    joined = []
    for r in decision_rows:
        uid = r["id"]
        identity = r["writer"], uid
        must(
            identity in outstanding and "label" not in r and "family" not in r,
            "Joined row duplicated or leaked",
        )
        outstanding.remove(identity)
        x = index[uid]
        must(
            (x["group"], x["corpus"], x["phi"])
            == (r["group"], r["corpus"], r["fourth"] is not None)
            and refs[uid]["id"] == uid,
            "Item linkage",
        )
        record = dict(r, label=refs[uid]["label"])
        if uid in paired:
            record.update(family=paired[uid]["family"])
        joined.append(record)
    must(not outstanding, "A source or writer is missing")
    return joined


def join():
    from studies.review_value.evaluation.schema import validate
    from studies.review_or_resample.stint_analysis import _groups

    proof = reviewed()
    data, routes = schedule.population()
    # This marker is written before parsing any evaluation reference.
    marker = JOIN / "opening.json"
    if not marker.exists():
        put(marker, dict(proof=proof, opened=now()))
    must(json_read(marker)["proof"] == proof, "Different prior opening")
    if JOIN_FILE.exists():
        return verify()
    refs = {}
    for c in ALL:
        wanted = {r["id"] for r in data if r["corpus"] == c}
        refs.update(selected(WORK / "keys" / (c + ".jsonl"), wanted, {"id", "label"}))
    worlds = {r["id"] for r in data if r["corpus"] == "stints"}
    paired = selected(
        WORK / "keys/stints_pairs.jsonl", worlds, {"id", "group", "family", "role", "label"}
    )
    _groups(paired.values(), worlds)
    results = combine(data, routes, records(prejoin.OUTPUT / "decisions.jsonl"), refs, paired)
    validate(results)
    lines(JOIN / "decisions.jsonl", results)
    lines(JOIN / "stints_pairs.jsonl", [paired[k] for k in sorted(paired)])
    put(
        JOIN_FILE,
        dict(
            **proof,
            opened=json_read(marker)["opened"],
            files={k: digest(JOIN / (k + ".jsonl")) for k in TOTALS},
            items=len(data),
            writer_inputs=len(results),
        ),
    )
    return verify()


def verify():
    doc = json_read(JOIN_FILE)
    marker = json_read(JOIN / "opening.json")
    must(
        doc["opened"] == marker["opened"] and all(doc[k] == v for k, v in marker["proof"].items()),
        "Changed join identity",
    )
    for k in TOTALS:
        must(digest(JOIN / (k + ".jsonl")) == doc["files"][k], "Changed score input")
    return doc


def analysis_inputs():
    """After release no new key access is needed to reproduce a single statistic."""
    spec = commitment.verify(online=False)
    doc = verify()
    must(
        doc["study"] == fingerprint(spec)
        and doc["predictions"] == fingerprint(prejoin.verify(False))
        and doc["audit"] == digest(DECISION),
        "Changed release",
    )
    roster = schedule.population()[0]
    return (
        list(records(JOIN / "decisions.jsonl")),
        roster,
        json_read(schedule.POP / "links.json"),
        list(records(JOIN / "stints_pairs.jsonl")),
        {
            k: list(records(prejoin.OUTPUT / (k + ".jsonl")))
            for k in prejoin.TABLES
            if k != "decisions"
        },
    )


if __name__ == "__main__":
    print("Private release verified", fingerprint(join()))
