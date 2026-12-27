"""Offline, blind table forms. No references or unscored cases enter this module."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT / "artifacts/reviewer"
PRIVATE = ARCHIVE / "review_value/human"
PLAN = "8253db0788b5133948cec747ece76816f09f90a896385734da971007ca6e7325"
JOINT = "25354c6cf2f80b00b597d2123da38b6875e31dd18536721acd58af413e52ea3d"
NOTICE = "2b53353b6008c8f69e879eb6433c438467cbc16f2f84f30ba6c11c9f1f951563"
TABFACT = "2ab782ba42b5808076ac91fec846473aa5315a79"
SEED = 730137
READERS = ("first", "second")
N = 1700
COUNTS = {"split": 165, "unanimous": 1533, "invalid": 2}
SAMPLE = 165
PREFIX = "Is the claim entailed by the table? Answer YES if entailed and NO otherwise.\n\nCaption: "
TABLE = "\nTable (first row is the header, # separates columns):\n"
CLAIM = "\n\nClaim: "


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def compact(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def checked(path, expected):
    content = path.read_bytes()
    require(digest(content) == expected, "Frozen input digest mismatch")
    return content


@dataclass(frozen=True)
class Case:
    uid: str
    stratum: str
    caption: str
    rows: tuple[tuple[str, ...], ...]
    claim: str

    def stimulus(self):
        # Explicit allow-list. Do not serialize the dataclass, IDs or metadata.
        return {"caption": self.caption, "rows": [list(r) for r in self.rows], "claim": self.claim}


def case_for(source, roster, ballot):
    require(set(source) == {"id", "group", "uri", "task", "task_sha256"}, "Source schema")
    require(set(roster) == {"id", "group", "task_sha256"}, "Roster schema")
    require(
        set(ballot) == {"id", "group", "drafts", "votes", "blind", "signals", "pooled"},
        "Require blind ballots",
    )
    require(all(source[k] == v for k, v in roster.items()), "Roster mismatch")
    require(all(source[k] == ballot[k] for k in ("id", "group")), "Ballot mismatch")
    task = source["task"]
    require(digest(task.encode()) == source["task_sha256"], "Task mismatch")
    require(
        task.startswith(PREFIX) and task.count(TABLE) == task.count(CLAIM) == 1,
        "Unexpected table format",
    )
    caption, table = task.removeprefix(PREFIX).split(TABLE)
    body, claim = table.split(CLAIM)
    rows = tuple(tuple(line.split("#")) for line in body.splitlines())
    require(
        caption.strip() and claim.strip() and len(rows) >= 2 and len(rows[0]) >= 2,
        "Incomplete source",
    )
    require(all(len(row) == len(rows[0]) for row in rows), "Ragged table")
    require("\n".join("#".join(row) for row in rows) == body.replace("\r\n", "\n"), "Lossy parse")
    drafts = ballot["drafts"]
    require(
        type(drafts) is list
        and len(drafts) == 3
        and all(v is None or (type(v) is int and v in (0, 1)) for v in drafts),
        "Writer format",
    )
    if None in drafts:
        stratum = "invalid"
    else:
        stratum = "split" if len(set(drafts)) == 2 else "unanimous"
    return Case(source["id"], stratum, caption, rows, claim)


def archive():
    checked(HERE / "design.md", PLAN)
    seal = json.loads(checked(ROOT / "studies/draft_eval/predictions/joint.json", JOINT))
    meta = seal["predictions"]["tabfact"]
    require(meta["n"] == N, "Unexpected roster size")
    ballots = checked(
        ARCHIVE / "draft_eval/private/evaluation/tabfact.blind.jsonl", meta["ballots"]
    ).splitlines()
    roster = checked(
        ROOT / "studies/drafts/results/v2/tabfact.proposed.jsonl", seal["rosters"]["tabfact"]
    ).splitlines()
    require(len(roster) == len(ballots) == N, "Unexpected archive size")
    cases = []
    groups = set()
    path = ARCHIVE / "drafts/inputs/future/tabfact.jsonl"
    # Stop at the scored prefix. Verify each task against its sealed individual digest.
    with path.open("rb") as stream:
        for raw, entry, ballot in zip(islice(stream, N), roster, ballots, strict=True):
            source = json.loads(raw)
            groups.add(source["group"])
            cases.append(case_for(source, json.loads(entry), json.loads(ballot)))
    require(len(groups) == len({c.uid for c in cases}) == N, "Duplicate observation")
    require(Counter(c.stratum for c in cases) == COUNTS, "Unexpected dispute counts")
    with ZipFile(ARCHIVE / "drafts/sources/tabfact.zip") as release:
        notice = release.read(f"Table-Fact-Checking-{TABFACT}/LICENSE")
    require(digest(notice) == NOTICE, "Source notice changed")
    return cases, notice.decode()


def order(cases, namespace):
    def rank(c):
        return digest(compact([SEED, namespace, c.uid])), c.uid

    return sorted(cases, key=rank)


def select(cases, sample=SAMPLE):
    split = [c for c in cases if c.stratum == "split"]
    controls = order((c for c in cases if c.stratum == "unanimous"), "controls")
    require(len(controls) >= sample > 0, "Insufficient controls")
    return split + controls[:sample]


def packet(cases, notice):
    require(cases, "An empty form must not be issued")
    data = {"items": [c.stimulus() for c in cases], "notice": notice}
    template = (HERE / "workbook.html").read_bytes()
    # The receipt binds the answers to this presentation and order. No secret ID is needed.
    packet_id = digest(template + compact(data))
    raw = compact(dict(data, packet=packet_id))
    # Script data needs HTML-safe escaping even when its MIME type is application/json.
    encoded = raw.replace(b"<", b"\\u003c").replace(b">", b"\\u003e").replace(b"&", b"\\u0026")
    marker = b"__OFFLINE_PACKET__"
    require(template.count(marker) == 1, "Template marker")
    return packet_id, template.replace(marker, encoded)
