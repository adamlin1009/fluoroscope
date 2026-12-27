"""Create, check, refer and seal offline human readings. No benchmark keys in this module."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from zipfile import ZipFile

from studies.review_value.human.forms import ARCHIVE, NOTICE, TABFACT, compact, digest
from studies.review_value.human.workflow import decide, store, validate

from .archive import HERE, PRIVATE, OLD, check, sha
from .sampling import allocate, frame, order

HOME = PRIVATE / "human"
ROLES = ("first", "second")
CITE = re.compile(r"^L([1-9][0-9]*)\s+(\S[\s\S]*)$")
MARKER = b"__OFFLINE_PACKET__"


def lines(body):
    return [line for line in re.split(r"(?<=[.!?]) (?=[A-Z])|\r?\n", body) if line.strip()]


def display(case):
    """Construct a safe structured view and preserve the exact model input separately."""
    rule, body, question = case.text.split("\n\n")
    before, after, rows = [], [], []
    if case.task == "tabfact":
        cap, raw = body.split("\nTable (first row is the header, # separates columns):\n")
        before = [cap]
        for j, line in enumerate(raw.splitlines()):
            rows.append([[v, j == 0, 1, 1] for v in line.split("#")])
        check(len(rows) > 1 and len(set(map(len, rows))) == 1, "Bad table")
    elif case.task == "semtab":
        cap, raw = body.split("<table>")
        cells, notes = raw.split("</table>")
        before = lines(cap)
        after = lines(notes)
        for row in ET.fromstring("<table>" + cells + "</table>").iter("tr"):
            group = []
            for cell in row:
                check(
                    cell.tag in ("td", "th")
                    and len(cell) == 0
                    and set(cell.attrib) <= {"rowspan", "colspan"},
                    "Unknown table markup",
                )
                spans = [int(cell.get(k, "1")) for k in ("rowspan", "colspan")]
                check(min(spans) > 0, "Bad table span")
                group.append([cell.text or "", cell.tag == "th", *spans])
            rows.append(group)
        check(rows, "No scientific table")
    else:
        check(case.task in ("boolq", "scitail", "ruletaker"), "Unexpected historical task")
        before = lines(body)
    check((before or rows) and rule and question, "Missing evidence")
    return {
        "rule": rule,
        "claim": question,
        "before": before,
        "rows": rows,
        "after": after,
        "raw": case.text,
    }


def notices():
    with ZipFile(ARCHIVE / "drafts/sources/tabfact.zip") as z:
        notice = z.read(f"Table-Fact-Checking-{TABFACT}/LICENSE")
    check(digest(notice) == NOTICE, "Changed source notice")
    return """Source credits. Read without visiting any links. Line numbers, headings and display formatting were added. The original question wording is available under the evidence.

TabFact (Chen et al., 2020) and BoolQ (Clark et al., 2019). Text and tables from Wikipedia contributors, CC BY-SA 3.0, https://creativecommons.org/licenses/by-sa/3.0/. Title or caption supplied on each case where available. https://github.com/wenhuchen/Table-Fact-Checking and https://github.com/google-research-datasets/boolean-questions
SEM-TAB-FACTS, Wang, Mahajan, Danilevsky and Rosenthal (2021). Manual training tables, reformatted. CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ and https://sites.google.com/view/sem-tab-facts
SciTail, Khot, Sabharwal and Clark (2018), A Textual Entailment Dataset from Science Question Answering. Allen Institute for AI.
RuleTaker, Clark, Tafjord and Richardson (2020), Transformers as Soft Reasoners over Language. Allen Institute for AI, https://github.com/allenai/ruletaker
TabFact source notice
""" + notice.decode()


def packet(ordered, role, notice):
    template = (HERE / "workbook.html").read_bytes()
    check(ordered and template.count(MARKER) == 1, "Missing packet or template")
    payload = {"items": [display(c) for c in ordered], "notice": notice}
    token = digest(template + compact([role, payload]))
    raw = compact(dict(**payload, packet=token))
    raw = raw.replace(b"<", b"\\u003c").replace(b">", b"\\u003e").replace(b"&", b"\\u0026")
    return token, template.replace(MARKER, raw)


def issue(root, cases, role, notice, create):
    cases = order(cases, role)
    token, html = packet(cases, role, notice)
    path = root / role / "workbook.html"
    store(path, html, create)
    check(set(path.parent.iterdir()) == {path}, "Unexpected file in reader directory")
    return cases, token, digest(html)


def prepare(root, cases, meta, notice, create):
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        (root / "returns").mkdir(mode=0o700, exist_ok=True)
    forms = {role: issue(root, cases, role, notice, create) for role in ROLES}
    mapping = {role: [c.uid for c in form[0]] for role, form in forms.items()}
    check(len(set(mapping["first"])) == len(cases), "Duplicate unit")
    check(len(cases) == 1 or mapping["first"] != mapping["second"], "Shared issue order")
    store(root / "coordinator/map.json", compact(mapping), create)
    receipt = {
        "design": meta,
        "forms": {role: form[2] for role, form in forms.items()},
        "mapping_sha256": digest(compact(mapping)),
    }
    store(root / "coordinator/receipt.json", compact(receipt), create)
    return forms, receipt


def valid_return(data, form):
    cases, token, _ = form
    ratings = validate(data, token, cases)
    for row, case in zip(json.loads(data)["records"], cases, strict=True):
        match = CITE.fullmatch(row["note"].strip())
        content = display(case)
        size = sum(len(content[k]) for k in ("rows", "before", "after"))
        check(
            match is not None and int(match[1]) <= size and len(match[2].encode("utf-16-le")) >= 16,
            f"Check evidence citation and reason for position {row['position']}",
        )
    return ratings


def returned(root, role, form):
    path = root / "returns" / (role + ".json")
    check(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 2_000_000,
        "A final return is required for " + role,
    )
    data = path.read_bytes()
    return valid_return(data, form), data


def resolve(root, cases, meta, notice, stage):
    check(stage in ("refer", "seal", "verify"), "Unknown stage")
    forms, receipt = prepare(root, cases, meta, notice, False)
    returned_forms = {k: returned(root, k, forms[k]) for k in ROLES}
    a, b = [returned_forms[k][0] for k in ROLES]
    referrals = [c for c in cases if decide(a[c.uid], b[c.uid])[0] == "refer"]
    local = root / "coordinator"
    ref = {
        "receipt": digest(compact(receipt)),
        "originals": {k: digest(v[1]) for k, v in returned_forms.items()},
        "order": [c.uid for c in order(referrals, "third")],
    }
    store(local / "referrals.json", compact(ref), stage == "refer")
    for role, (_, raw) in returned_forms.items():
        store(local / (role + ".json"), raw, stage == "refer")
    if referrals:
        adjudicator = issue(root, referrals, "third", notice, stage == "refer")
    else:
        check(
            not (root / "third").exists() and not (root / "returns/third.json").exists(),
            "Unexpected adjudication",
        )
    if stage == "refer":
        return {"referrals": len(referrals)}
    third, proof = {}, None
    if referrals:
        third, raw = returned(root, "third", adjudicator)
        store(local / "third.json", raw, stage == "seal")
        proof = dict(form=adjudicator[2], response=digest(raw))
    decisions = {}
    for uid in a:
        status, label = decide(a[uid], b[uid], third.get(uid))
        check(status != "refer", "Incomplete")
        decisions[uid] = dict(
            first=a[uid], second=b[uid], third=third.get(uid), status=status, answer=label
        )
    data = compact({"initial": digest(compact(ref)), "third": proof, "results": decisions})
    store(local / "dispositions.json", data, stage == "seal")
    return {
        "sha256": digest(data),
        "counts": dict(Counter(v["status"] for v in decisions.values())),
    }


def bundle():
    entries = frame()
    cases, meta = allocate(entries)
    meta["commitments"] = {
        p.name: sha(p)
        for p in (
            HERE / "human.md",
            HERE / "sampling.py",
            HERE / "workbook.html",
            OLD / "manifests/selection.json",
            OLD / "predictions/joint.json",
        )
    }
    return entries, cases, meta, notices()


def execute(stage):
    entries, cases, meta, notice = bundle()
    if stage in ("prepare", "check"):
        return prepare(HOME, cases, meta, notice, stage == "prepare")[1]
    if stage == "analyze":
        from .human_score import after_seal

        receipt = resolve(HOME, cases, meta, notice, "verify")
        return after_seal(HOME, entries, cases, receipt)
    return resolve(HOME, cases, meta, notice, stage)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "check", "refer", "seal", "verify", "analyze"))
    print(json.dumps(execute(p.parse_args().stage), indent=2, sort_keys=True))
