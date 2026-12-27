"""Pre-acquisition overlap audit. Takes only staged inputs and source links.

Run before context filtering, tier selection or any access to new predictions.
See reviews/leakage.md for what the lexical screen can and cannot identify.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser

import numpy as np
from scipy.sparse import csr_matrix

Row = Mapping[str, str]
Ranked = Mapping[str, Sequence[Row]]
FIELDS = {"id", "group", "corpus", "source", "task", "query"}
PUBLISHED = {"tabfact", "boolq", "semtab", "scitail", "ruletaker"}
HEADINGS = {
    "tabfact": (
        "Caption: ",
        "\nTable (first row is the header, # separates columns):\n",
    ),
    "boolq": ("Article: ", "\nPassage: "),
}


def _digest(ranked: Ranked) -> bytes:
    h = hashlib.sha256()
    for corpus in sorted(ranked):
        h.update(json.dumps(corpus).encode())
        for row in ranked[corpus]:
            h.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())
    return h.digest()


@dataclass
class Audit:
    excluded: dict[str, str]
    summary: dict
    _components: dict[str, str] = field(repr=False)
    _digest: bytes = field(repr=False)

    def select(self, ranked: Ranked) -> dict[str, list[Row]]:
        """Keep input order. Changing the ranked inputs requires a new audit."""
        if _digest(ranked) != self._digest:
            raise ValueError("Ranked inputs changed since audit")
        return {
            corpus: [r for r in rows if r["group"] in self._components]
            for corpus, rows in ranked.items()
        }

    def links_for(self, groups: Iterable[str]) -> list[list[str]]:
        """Restrict *components* to final groups, keeping paths via omitted members."""
        members = defaultdict(list)
        for group in sorted(set(groups)):
            if group not in self._components:
                raise ValueError("Unknown or excluded group")
            members[self._components[group]].append(group)
        return [[ids[0], other] for ids in members.values() for other in ids[1:]]

    @property
    def sensitivity(self) -> list[list[str]]:
        return self.links_for(self._components)


class _Components:
    def __init__(self, groups):
        self.parent = {g: g for g in groups}

    def find(self, g):
        while self.parent[g] != g:
            self.parent[g] = self.parent[self.parent[g]]
            g = self.parent[g]
        return g

    def join(self, g, h):
        a, b = self.find(g), self.find(h)
        self.parent[max(a, b)] = min(a, b)


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


class _Cells(HTMLParser):
    """Read the text of cells in order, excluding HTML structure and span counts."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.cells = []
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag in {"td", "th"}:
            self.in_cell = True

    def handle_data(self, data):
        if self.in_cell:
            self.cells.append(data)

    def handle_endtag(self, tag):
        if tag in {"td", "th"}:
            self.in_cell = False


def _evidence(row: Row) -> tuple[str, str]:
    corpus, source = row["corpus"], row["source"]
    title = ""
    if corpus in HEADINGS:
        prefix, marker = HEADINGS[corpus]
        heading, sep, source = source.partition(marker)
        title = _normalize(heading.removeprefix(prefix))
        if not sep or not heading.startswith(prefix) or not title:
            raise ValueError("Unrecognized archived source block")
    elif corpus == "semtab":
        table = re.search(r"<table\b[^>]*>.*?</table>", source, flags=re.DOTALL)
        if not table:
            raise ValueError("Missing SEM-TAB-FACTS table")
        parser = _Cells()
        parser.feed(table[0])
        parser.close()
        source = " ".join(parser.cells)
    body = _normalize(source)
    if not body:
        raise ValueError("No normalized source words")
    return title, body


@dataclass(frozen=True)
class _Text:
    group: str
    role: str
    words: str


def _index(texts: list[_Text]) -> csr_matrix:
    """Sparse binary incidence on literal strings, including sub-five-word documents."""
    vocab = {}
    indices = array("i")
    offsets = array("i", [0])
    for text in texts:
        tokens = text.words.split()
        units = {" ".join(tokens[i : i + 5]) for i in range(max(1, len(tokens) - 4))}
        indices.extend(sorted(vocab.setdefault(u, len(vocab)) for u in units))
        offsets.append(len(indices))
    return csr_matrix(
        (
            np.ones(len(indices), dtype=np.int32),
            np.frombuffer(indices, dtype=np.int32),
            np.frombuffer(offsets, dtype=np.int32),
        ),
        shape=(len(texts), len(vocab)),
    )


def _matches(texts: list[_Text], block: int = 192):
    """Exact all-pairs scan. Block the product to bound repeated-template memory."""
    x = _index(texts)
    xt = x.T.tocsr()
    counts = np.diff(x.indptr)
    for start in range(0, len(texts), block):
        hits = (x[start : start + block] @ xt).tocoo()
        i, j, shared = hits.row + start, hits.col, hits.data
        total = counts[i] + counts[j] - shared
        smaller = np.minimum(counts[i], counts[j])
        use_containment = smaller >= 8
        near = 20 * shared >= 13 * total
        contains = use_containment & (20 * shared >= 13 * smaller)
        for k in np.flatnonzero((i < j) & (near | contains)):
            a, b = texts[i[k]], texts[j[k]]
            if a.group == b.group:
                continue
            if a.words == b.words:
                kind = "equal"
            elif 5 * shared[k] >= 4 * total[k]:
                kind = "jaccard"
            elif use_containment[k] and 5 * shared[k] >= 4 * smaller[k]:
                kind = "containment"
            elif near[k]:
                kind = "weak_jaccard"
            else:
                kind = "weak_containment"
            yield a, b, kind


def _validate(ranked: Ranked, prior: Sequence[Row]) -> dict[str, str]:
    if set(ranked) - PUBLISHED - {"stints"}:
        raise ValueError("Unknown corpus")
    groups, ids = {}, set()
    worlds = defaultdict(list)

    def add(row, corpus=None):
        if set(row) != FIELDS or any(type(v) is not str or not v.strip() for v in row.values()):
            raise ValueError("Expected exactly the six unlabeled input fields")
        if row["source"] not in row["task"] or row["query"] not in row["task"]:
            raise ValueError("Rendered task is missing the exact source or query")
        if (corpus is None and row["corpus"] not in PUBLISHED) or (
            corpus is not None and row["corpus"] != corpus
        ):
            raise ValueError("Corpus mismatch")
        if row["id"] in ids:
            raise ValueError("Repeated item ID")
        ids.add(row["id"])
        g = row["group"]
        if g in groups and not (corpus == groups[g] == "stints"):
            raise ValueError("Repeated source group")
        groups[g] = row["corpus"]
        if corpus == "stints":
            worlds[g].append(row["query"])

    for row in prior:
        add(row)
    for corpus, rows in ranked.items():
        for row in rows:
            add(row, corpus)
    if any(len(q) != 3 or len(set(q)) != 1 for q in worlds.values()):
        raise ValueError("Expected three stint worlds with one common claim")
    return groups


def audit(
    ranked: Ranked,
    prior: Iterable[Row],
    *,
    prior_links: Iterable[Mapping] = (),
    extra_links: Iterable[Sequence[str]] = (),
) -> Audit:
    """Return exclusions, aggregate diagnostics and sensitivity components.

    In production supply all archived cohorts and excluded cases as prior, the
    complete legacy link file, and all adapter sensitivity edges. Inputs must
    include the endpoints of every supplied link. No labels or responses.
    """
    prior = list(prior)
    groups = _validate(ranked, prior)
    old = {r["group"] for r in prior}
    strong, broad = _Components(groups), _Components(groups)
    counts = Counter()

    def link(g, h, reason, hard=True):
        if g == h or any(groups.get(v) not in PUBLISHED for v in (g, h)):
            raise ValueError("Invalid source link")
        if hard:
            strong.join(g, h)
        broad.join(g, h)
        counts[reason] += 1

    for edge in prior_links:
        allowed = {"left", "right", "left_split", "right_split", "intersection", "smaller", "union"}
        if not isinstance(edge, Mapping) or not {"left", "right"} <= set(edge) <= allowed:
            raise ValueError("Expected historical link fields only")
        link(edge["left"], edge["right"], "historical")
    for edge in extra_links:
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            raise ValueError("Bad sensitivity edge")
        link(*edge, "adapter", hard=False)

    texts, titles = [], {}
    candidates = [r for rows in ranked.values() for r in rows]
    for row in prior + candidates:
        g, corpus = row["group"], row["corpus"]
        if corpus == "stints":
            continue
        title, body = _evidence(row)
        if title and title in titles:
            link(g, titles[title], "title")
        elif title:
            titles[title] = g
        texts.append(_Text(g, "source", body))
        query = _normalize(row["query"])
        tokens = query.split()
        if corpus != "ruletaker" and len(tokens) >= 8 and len(set(tokens)) >= 5:
            texts.append(_Text(g, "query", query))
    for a, b, kind in _matches(texts):
        reason = "_".join([*sorted([a.role, b.role]), kind])
        link(a.group, b.group, reason, hard=not kind.startswith("weak_"))

    prior_roots = {broad.find(g) for g in old}
    strata = defaultdict(set)
    for group, corpus in groups.items():
        strata[broad.find(group)].add(corpus)
    mixed = {root for root, names in strata.items() if len(names) > 1}
    retained, excluded, seen = {}, {}, set()
    for r in candidates:
        g = r["group"]
        root, component = broad.find(g), strong.find(g)
        if root in prior_roots:
            excluded[g] = "prior"
        elif root in mixed:
            excluded[g] = "mixed_corpora"
        elif component in seen and g not in retained:
            excluded[g] = "later_rank"
        else:
            retained[g] = root
            seen.add(component)

    sizes = Counter(retained.values())
    by_corpus = {}
    for corpus in sorted(ranked):
        reasons = Counter(excluded.get(g, "retained") for g in {r["group"] for r in ranked[corpus]})
        by_corpus[corpus] = dict(sorted(reasons.items()))
    summary = {
        "prior_groups": dict(sorted(Counter(r["corpus"] for r in prior).items())),
        "candidate_groups": by_corpus,
        "fields_compared": dict(sorted(Counter(t.role for t in texts).items())),
        "matches": dict(sorted(counts.items())),
        "sensitivity_components_with_multiple_groups": sum(v > 1 for v in sizes.values()),
        "sensitivity_groups_in_these_components": sum(v for v in sizes.values() if v > 1),
        "largest_retained_component": max(sizes.values(), default=0),
    }
    return Audit(excluded, summary, retained, _digest(ranked))
