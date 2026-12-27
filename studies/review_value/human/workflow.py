"""Coordinator-only workflow. Keep all exports, order maps and digests outside the forms."""

import json
import os
import tempfile
from collections import Counter

from .forms import (
    COUNTS,
    JOINT,
    PLAN,
    READERS,
    SEED,
    compact,
    digest,
    order,
    packet,
    require,
)

CODES = ("clear", "wording", "table", "evidence", "other")


def store(path, content, create):
    """Commit once, or compare a replay without overwriting any prior bytes."""
    if create and not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as pending:
            pending.write(content)
            pending.flush()
            os.fsync(pending.fileno())
            os.link(pending.name, path)
    require(
        path.is_file() and not path.is_symlink() and path.read_bytes() == content,
        "Missing or changed private record",
    )


def unique(pairs):
    require(len(pairs) == len(dict(pairs)), "Duplicate key in return")
    return dict(pairs)


def validate(raw, token, cases):
    require(len(raw) <= 2_000_000, "Oversized return")
    data = json.loads(raw, object_pairs_hook=unique)
    require(
        type(data) is dict and set(data) == {"packet", "kind", "current", "records"},
        "Invalid return schema",
    )
    require(data["kind"] == "final" and data["packet"] == token, "Wrong form or checkpoint")
    require(type(data["current"]) is int and 1 <= data["current"] <= len(cases), "Position")
    require(type(data["records"]) is list and len(data["records"]) == len(cases), "Incomplete")
    answers = {}
    for i, (c, r) in enumerate(zip(cases, data["records"], strict=True), 1):
        require(
            type(r) is dict and set(r) == {"position", "answer", "code", "note"},
            "Invalid answer schema",
        )
        require(type(r["position"]) is int and r["position"] == i, "Order changed")
        require(r["answer"] in ("YES", "NO") and r["code"] in CODES, "Invalid decision")
        require(
            type(r["note"]) is str
            and r["note"].strip()
            and len(r["note"].encode("utf-16-le")) <= 800,
            "Missing or oversized note",
        )
        require(c.uid not in answers, "Repeated case")
        answers[c.uid] = (r["answer"], r["code"])
    return answers


def decide(a, b, third=None):
    """Any difference or flag goes to a fresh reader. Never consult the reference."""
    if a == b and a[1] == "clear":
        require(third is None, "Unexpected third answer")
        return "agreement", a[0]
    if third is None:
        return "refer", None
    if third[1] == "clear" and third[0] in (a[0], b[0]):
        return "adjudicated", third[0]
    return "unresolved", None


def issue(root, reader, cases, notice, create):
    ordered = order(cases, reader)
    token, content = packet(ordered, notice)
    path = root / reader / "workbook.html"
    store(path, content, create)
    require(set(path.parent.iterdir()) == {path}, "Reader folder contains extra files")
    return ordered, token, digest(content)


def prepare(root, cases, notice, create):
    if create:
        root.mkdir(exist_ok=True, mode=0o700)
        (root / "returns").mkdir(exist_ok=True, mode=0o700)
    require(root.is_dir() and not root.is_symlink(), "Missing private package")
    forms = {name: issue(root, name, cases, notice, create) for name in READERS}
    a, b = [forms[name][0] for name in READERS]
    require(a != b, "Reader orders must differ")
    ids = {name: [c.uid for c in items] for name, (items, _, _) in forms.items()}
    key = {"strata": {c.uid: c.stratum for c in cases}, "order": ids}
    record = compact(key)
    store(root / "coordinator/map.json", record, create)
    receipt = {
        "design_sha256": PLAN,
        "original_joint_sha256": JOINT,
        "seed": SEED,
        "frame": COUNTS,
        "selected": dict(Counter(c.stratum for c in cases)),
        "same_position": sum(x.uid == y.uid for x, y in zip(a, b, strict=True)),
        "mapping_sha256": digest(record),
        "forms_sha256": {name: form[2] for name, form in forms.items()},
    }
    store(root / "coordinator/receipt.json", compact(receipt), create)
    return forms, receipt


def read_export(root, reader, form):
    path = root / "returns" / (reader + ".json")
    require(path.is_file() and not path.is_symlink(), "Final return required for " + reader)
    raw = path.read_bytes()
    return validate(raw, form[1], form[0]), raw


def disposition(root, cases, notice, stage):
    """Issue the independent third packet only after both initial returns validate."""
    require(stage in ("refer", "seal", "verify"), "Invalid workflow stage")
    forms, receipt = prepare(root, cases, notice, False)
    returns = {name: read_export(root, name, forms[name]) for name in READERS}
    a, b = [returns[name][0] for name in READERS]
    referrals = [c for c in cases if decide(a[c.uid], b[c.uid])[0] == "refer"]
    coordinator = root / "coordinator"
    initial = {name: digest(raw) for name, (_, raw) in returns.items()}
    referrals_record = {
        "issued_sha256": digest(compact(receipt)),
        "returns_sha256": initial,
        "referral_order": [c.uid for c in order(referrals, "third")],
    }
    # Lock the two returns *before* issuing the third form.
    store(coordinator / "referrals.json", compact(referrals_record), stage == "refer")
    for name, (_, raw) in returns.items():
        store(coordinator / (name + ".json"), raw, stage == "refer")
    if referrals:
        third_form = issue(root, "third", referrals, notice, stage == "refer")
    else:
        require(
            not (root / "third").exists() and not (root / "returns/third.json").exists(),
            "Unrequested adjudication",
        )
    if stage == "refer":
        return {"referred": len(referrals)}
    third, third_digest = {}, None
    if referrals:
        third, raw = read_export(root, "third", third_form)
        store(coordinator / "third.json", raw, stage == "seal")
        third_digest = digest(raw)
    results = {}
    for c in cases:
        uid = c.uid
        status, answer = decide(a[uid], b[uid], third.get(uid))
        require(status != "refer", "Incomplete adjudication")
        results[uid] = {
            "first": a[uid],
            "second": b[uid],
            "third": third.get(uid),
            "status": status,
            "answer": answer,
        }
    content = compact(
        {
            "referrals_sha256": digest(compact(referrals_record)),
            "third_form_sha256": third_form[2] if referrals else None,
            "third_return_sha256": third_digest,
            "results": results,
        }
    )
    store(coordinator / "dispositions.json", content, stage == "seal")
    return {
        "sealed_sha256": digest(content),
        "counts": dict(Counter(row["status"] for row in results.values())),
    }
