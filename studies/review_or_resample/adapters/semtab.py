"""Local-only intake of SEM-TAB-FACTS manual train, with the original table geometry."""

import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from html import escape
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

BASE = Path("artifacts/reviewer/expansion")
CORPUS = "semtab"
VERSION = "v1.3.2"
SEED = 730109
ARCHIVE = f"train_manual_{VERSION}.zip"
URL = "https://drive.google.com/file/d/1yObzEEZJ8qM7ZjrMcbtKZ-jofpL820ft/view"
SHA256 = "f03598353de9b8463747d1e39e8b4e5c3ad154e6058cc1d2202826bfe5ba1bae"
QUESTION = "Does the table support the claim? Answer YES if entailed and NO if refuted."
CONTROL = re.compile(
    r"<\|[^>\n]+?\|>|</?(?:s|start_of_turn|end_of_turn|think)>|\[/?INST\]|\ufffd|\x00",
    re.IGNORECASE,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def digest(x):
    return hashlib.sha256(encode(x)).hexdigest()


@dataclass(frozen=True)
class Table:
    paper: str
    caption: str
    body: str
    source: str
    claims: tuple[tuple[str, str], ...]
    missing_figure: bool


def html_tables(raw):
    """HTML consists of concatenated XHTML documents with some undeclared prefixes."""
    body = re.sub(r"<!DOCTYPE[^>]*>", "", raw.decode("utf-8"))
    root = ET.fromstring(f'<doc xmlns:mml="urn:mathml" xmlns:xlink="urn:xlink">{body}</doc>')
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    tables = root.findall("html/table")
    require(len(tables) == len(root), "Expected a single table per HTML document")
    return tables


def note_text(node):
    """Extract only visible note content. Preserve paragraphs and script positions."""
    if node.tag in {"evidence", "annotation", "statement", "statements"}:
        return ""
    if node.tag == "hsp":
        return " "
    text = node.text or ""
    for part in node:
        text += note_text(part) + (part.tail or "")
    if node.tag in {"sup", "inf"}:
        return ("^" if node.tag == "sup" else "_") + "{" + text.strip() + "}"
    if node.tag == "msub":
        require(len(node) == 2, "Unexpected math note")
        return note_text(node[0]) + "_{" + note_text(node[1]).strip() + "}"
    return text


def metadata(table, name):
    values = table.findall(name)
    require(len(values) <= 1, "Repeated XML metadata")
    return values[0].attrib["text"] if values else ""


def verify_grid(markup, xml_rows, nhead):
    """Re-expand rendered HTML independently, including implied column positions."""
    parsed = ET.fromstring(markup)
    require(len(parsed.findall("thead/tr")) == nhead, "Header boundary changed")
    occupied = set()
    width = 0
    for i, (row, original) in enumerate(zip(parsed.findall("*/tr"), xml_rows, strict=True)):
        j = 0
        for cell, raw in zip(row, original.findall("cell"), strict=True):
            while (i, j) in occupied:
                j += 1
            h, w = int(cell.get("rowspan", "1")), int(cell.get("colspan", "1"))
            require(
                (i, i + h - 1, j, j + w - 1)
                == tuple(
                    int(raw.attrib[k]) for k in ("row-start", "row-end", "col-start", "col-end")
                )
                and (cell.text or "") == raw.attrib["text"]
                and not len(cell),
                "Rendered table differs from input XML",
            )
            for r in range(i, i + h):
                for c in range(j, j + w):
                    require((r, c) not in occupied and r < len(xml_rows), "Overlapping spans")
                    occupied.add((r, c))
            j += w
            width = max(width, j)
    require(width and len(occupied) == width * len(xml_rows), "Incomplete rectangular table")


def render_table(xml, html, counts):
    """XML is authoritative for cell text. Header boundaries and extra notes require HTML."""
    label = html.find("label")
    heading = "".join(label.itertext()).strip() if label is not None else ""
    require(heading and heading == xml.attrib["id"], "Table heading mismatch")
    head = html.findall("tgroup/thead/tr")
    body = html.findall("tgroup/tbody/tr")
    rows = xml.findall("row")
    require(body and len(rows) == len(head) + len(body), "HTML/XML row mismatch")
    counts["multirow_headers"] += int(len(head) > 1)
    counts["without_header"] += int(not head)
    counts["rows"] += len(rows)
    text = []
    parts = ["<table>"]
    for i, (row, shape) in enumerate(zip(rows, head + body, strict=True)):
        require(int(row.attrib["row"]) == i, "Nonsequential row")
        if i == 0 and head:
            parts.append("<thead>")
        if i == len(head):
            if head:
                parts.append("</thead>")
            parts.append("<tbody>")
        tag = "th" if i < len(head) else "td"
        cells = []
        for cell, td in zip(row.findall("cell"), shape.findall("td"), strict=True):
            attrs = ""
            for axis in ("row", "col"):
                span = int(td.get(axis + "span", "1"))
                require(span >= 1, "Bad span")
                if span > 1:
                    counts[axis + "spans"] += 1
                    attrs += f' {axis}span="{span}"'
            value = cell.attrib["text"]
            text.append(value)
            counts["cells"] += 1
            counts["cell_text_differs_from_html"] += int(
                "".join(value.split()) != "".join("".join(td.itertext()).split())
            )
            cells.append(f"<{tag}{attrs}>{escape(value, quote=False)}</{tag}>")
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.extend(["</tbody>", "</table>"])
    markup = "\n".join(parts)
    verify_grid(markup, rows, len(head))
    caption, legend = metadata(xml, "caption"), metadata(xml, "legend")
    counts["without_caption"] += int(not caption)
    counts["legends"] += int(bool(legend))
    counts["tables_with_footnotes"] += int(html.find("table-footnote") is not None)
    for name, value in (("caption", caption), ("legend", legend)):
        source = html.find(name)
        raw = "".join(source.itertext()) if source is not None else ""
        require(bool(value.strip()) == bool(raw.strip()), "Missing XML or HTML metadata")
        counts[f"{name}_differs_from_html"] += int("".join(raw.split()) != "".join(value.split()))
    lines = [f"Caption: {caption}"] if caption else []
    # The visible heading matters to claims referring to a table by number.
    lines.extend([heading, markup])
    if legend:
        lines.append(f"Legend: {legend}")
    for tag, prefix in (("source", "Source note"), ("table-footnote", "Footnote")):
        for note in html.findall(tag):
            paragraphs = note.findall("note-para") if tag == "table-footnote" else [note]
            if tag == "table-footnote":
                require(
                    len(paragraphs) == len(note)
                    and not (note.text or "").strip()
                    and not any((p.tail or "").strip() for p in paragraphs),
                    "Unmapped note content",
                )
            values = [" ".join(note_text(p).split()) for p in paragraphs]
            require(values and all(values), "Empty HTML note")
            value = "\n".join(values)
            lines.append(f"{prefix}: {value}")
            counts[tag] += 1
    return caption, " ".join(text), "\n".join(lines)


def split_paper(paper, input_xml, html, output_xml, counts):
    """This is the only stage reading XML answer attributes. No output XML enters a task."""
    original = ET.fromstring(input_xml)
    annotated = ET.fromstring(output_xml)
    require(original.tag == annotated.tag == "document", "Unexpected XML root")
    by_id = {x.attrib["id"]: x for x in annotated.findall("table")}
    sources = original.findall("table")
    require(len(by_id) == len(sources) == len(annotated), "Unexpected training tables")
    counts["empty_papers"] += int(not sources)
    tables, keys = [], {}
    for table, layout in zip(sources, html_tables(html), strict=True):
        tid = table.attrib["id"]
        gold = by_id.pop(tid)
        # Match both the paper/table/statement identifiers and the original statement text.
        answers = {x.attrib["id"]: x for x in gold.findall("statements/statement")}
        statements = table.findall("statements/statement")
        require(
            len(statements) == len(answers) == len(gold.findall("statements/statement")),
            "Statement count mismatch",
        )
        claims = []
        for x in statements:
            sid, query = x.attrib["id"], x.attrib["text"]
            y = answers.pop(sid)
            require(query.strip() and y.attrib["text"] == query, "Changed statement")
            uid = "semtab-" + digest([CORPUS, paper, tid, sid])[:32]
            require(uid not in keys, "Repeated item ID")
            value = {"entailed": 1, "refuted": 0}.get(y.get("type"))
            require(value is not None, "Nonbinary training annotation")
            keys[uid] = value
            claims.append((uid, query))
        caption, body, source = render_table(table, layout, counts)
        missing = layout.find(".//inline-figure") is not None
        counts["external_figure_tables"] += int(missing)
        counts["external_figures"] += len(layout.findall(".//inline-figure"))
        counts["glyph_tags"] += len(layout.findall(".//glyph"))
        counts["tables"] += 1
        counts["claims"] += len(claims)
        tables.append(Table(paper, caption, body, source, tuple(claims), missing))
    return tables, keys


def ingest(archive):
    sources, keys, counts = [], {}, Counter()
    with archive.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == SHA256, "Unpinned archive")
        with ZipFile(stream) as release:
            names = release.namelist()
            require(len(names) == len(set(names)), "Duplicate archive member")
            papers = {}
            for tree, kind in (("input", "xml"), ("input", "html"), ("output", "xml")):
                pattern = re.compile(rf"{re.escape(VERSION)}/{tree}/([0-9]{{5}})\.{kind}")
                papers[tree, kind] = {m[1] for name in names if (m := pattern.fullmatch(name))}
            ids = papers["input", "xml"]
            require(len(ids) == 424 and all(v == ids for v in papers.values()), "Unpaired files")
            counts["papers"] = len(ids)
            for paper in sorted(ids):
                tables, answers = split_paper(
                    paper,
                    release.read(f"{VERSION}/input/{paper}.xml"),
                    release.read(f"{VERSION}/input/{paper}.html"),
                    release.read(f"{VERSION}/output/{paper}.xml"),
                    counts,
                )
                require(not (keys.keys() & answers.keys()), "Duplicate paper item ID")
                keys.update(answers)
                sources.extend(tables)
    require(len(keys) == 4506 and len(sources) == 981, "Unexpected manual-training totals")
    return sources, keys, counts


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def shingles(body):
    tokens = normalize(body).split()
    require(tokens, "Empty table body")
    return {tuple(tokens[i : i + 5]) for i in range(max(1, len(tokens) - 4))}


class Components:
    def __init__(self, papers):
        self.parent = {k: k for k in papers}

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def link(self, left, right):
        a, b = sorted((self.find(left), self.find(right)))
        self.parent[b] = a


def groups(tables, counts):
    """Link papers across *all* tables, including tables later ruled ineligible."""
    papers = {t.paper for t in tables}
    main, loose = Components(papers), Components(papers)
    sets = [shingles(t.body) for t in tables]
    for i, j in combinations(range(len(tables)), 2):
        a, b = tables[i].paper, tables[j].paper
        x, y = sets[i], sets[j]
        if a == b or 20 * min(len(x), len(y)) < 13 * max(len(x), len(y)):
            continue
        common = len(x & y)
        total = len(x) + len(y) - common
        if 20 * common >= 13 * total:
            loose.link(a, b)
            counts["body_pairs_at_065"] += 1
        if 5 * common >= 4 * total:
            main.link(a, b)
            counts["body_pairs_at_080"] += 1
    for name, entries in (
        ("caption", ((t.caption, t.paper) for t in tables)),
        ("claim", ((q, t.paper) for t in tables for _, q in t.claims)),
    ):
        seen = {}
        for value, paper in entries:
            norm = normalize(value)
            if norm and (other := seen.setdefault(norm, paper)) != paper:
                loose.link(paper, other)
                counts[f"repeated_{name}_cross_paper"] += 1
    parts = defaultdict(list)
    for p in sorted(papers):
        parts[main.find(p)].append(p)
    gids = {key: "semtab-group-" + digest([CORPUS, pp])[:32] for key, pp in parts.items()}
    return {p: gids[main.find(p)] for p in papers}, loose


def select(tables):
    """Rank only unlabeled items, keeping backups for a later whole-prompt fit check."""
    counts = Counter(
        body_pairs_at_080=0, body_pairs_at_065=0, control_excluded=0, duplicate_task_excluded=0
    )
    gids, loose = groups(tables, counts)
    choices = defaultdict(dict)
    for table in tables:
        group = gids[table.paper]
        for uid, query in table.claims:
            if table.missing_figure:
                counts["external_figure_excluded"] += 1
                continue
            task = f"{QUESTION}\n\n{table.source}\n\nClaim: {query}"
            if CONTROL.search(task) or CONTROL.search(table.body):
                counts["control_excluded"] += 1
                continue
            row = {
                "id": uid,
                "group": group,
                "source": table.source,
                "query": query,
                "task": task,
                "corpus": CORPUS,
            }
            if task in choices[group]:
                counts["duplicate_task_excluded"] += 1
                if choices[group][task]["id"] < uid:
                    continue
            choices[group][task] = row
    ranked, alternates = [], []
    for group in sorted(choices, key=lambda g: digest([SEED, "group", CORPUS, g])):
        items = sorted(
            choices[group].values(), key=lambda r: digest([SEED, "item", CORPUS, group, r["id"]])
        )
        ranked.append(items[0])
        alternates.extend(items[1:])
    blocks = defaultdict(set)
    for p, group in gids.items():
        if group in choices:
            blocks[loose.find(p)].add(group)
    links = sorted(pair for block in blocks.values() for pair in combinations(sorted(block), 2))
    counts.update(
        paper_components=len(set(gids.values())),
        groups_without_eligible_items=len(set(gids.values()) - choices.keys()),
        ranked_groups=len(ranked),
        alternates=len(alternates),
        sensitivity_links=len(links),
    )
    require(len({r["id"] for r in ranked + alternates}) == len(ranked + alternates), "Repeated ID")
    return ranked, alternates, links, counts


def stage(root, ranked, alternates, links, keys, audit):
    directory = root / "staging" / CORPUS
    key_path = root / "keys" / f"{CORPUS}.jsonl"
    require(not directory.exists() and not key_path.exists(), "Replay requires a fresh destination")
    directory.mkdir(mode=0o700, parents=True)
    key_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    for stem, rows in (("inputs", ranked), ("alternates", alternates), ("source_links", links)):
        if stem == "source_links":
            content = encode(rows) + b"\n"
            ext = "json"
        else:
            content = b"".join(encode(r) + b"\n" for r in rows)
            ext = "jsonl"
        audit[stem + "_sha256"] = hashlib.sha256(content).hexdigest()
        (directory / (stem + "." + ext)).write_bytes(content)
    with os.fdopen(os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as fp:
        for uid in sorted(r["id"] for r in ranked + alternates):
            fp.write(encode({"id": uid, "label": keys[uid]}) + b"\n")
    (directory / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=BASE / "dev" / CORPUS / ARCHIVE)
    parser.add_argument("--root", type=Path, default=BASE)
    args = parser.parse_args()
    tables, keys, counts = ingest(args.archive)
    ranked, alternates, links, grouping = select(tables)
    audit = {
        "corpus": CORPUS,
        "version": VERSION,
        "url": URL,
        "archive_sha256": SHA256,
        "seed": SEED,
        "ingestion": counts,
        "grouping": grouping,
    }
    stage(args.root, ranked, alternates, links, keys, audit)
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
