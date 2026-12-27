"""One-way intake of the original RuleTaker D≤3 synthetic training release."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
from unicodedata import normalize
from zipfile import ZipFile

CORPUS = "ruletaker"
SEED = 730109
BASE = Path("artifacts/reviewer/expansion")
ARCHIVE = "rule-reasoning-dataset-V2020.2.5.zip"
URL = f"https://aristo-data-public.s3-us-west-2.amazonaws.com/ruletaker/{ARCHIVE}"
ROOT = "rule-reasoning-dataset-V2020.2.5.0"
SHA256 = "080c8bca836603d9fea040e5a242bbd281f631255ca83428b7141ebf7f3deb0c"
MEMBERS = {
    "README.md": "1f573ba327844c372bdd765bcd84414bf8862986222ceb933f0786db4b741616",
    "original/depth-3/train.jsonl": "f60290672430cb3db084c2a27cfb5f5a0a505eda5ced99b0d4db5aac9162205f",
    "original/depth-3/meta-train.jsonl": "cb55b4d88e9c28afd89f31bead37779e75da7dcf18078578def8150410a85574",
}

INSTRUCTIONS = (
    "Is the statement true under these facts and rules? Answer YES if true and NO if false. "
    "Apply rules forward, including chains, over the entities named here. "
    "Use the closed-world assumption. A positive "
    "claim is false if it cannot be established. Its negation is then true, including "
    "in a rule condition. Respect explicit negative facts and conclusions."
)
VARIABLES = {"someone", "something"}
RELATIONS = {"chases", "eats", "visits", "likes", "needs", "sees"}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()


class Literal(NamedTuple):
    subject: str
    predicate: str
    obj: str
    polarity: str

    @property
    def atom(self):
        return self[:3]

    def form(self):
        return "(" + " ".join(json.dumps(x) for x in self) + ")"


class Clause(NamedTuple):
    body: tuple[Literal, ...]
    head: Literal

    def form(self):
        if not self.body:
            return self.head.form()
        return "((" + " ".join(x.form() for x in self.body) + ") -> " + self.head.form() + ")"


# The grammar is small enough to recover the formal rulebase from the actual prompt
# text. This makes the eligibility check independent of proofs and answer annotations.
def literal(text: str, condition=False) -> Literal:
    match = re.fullmatch(
        r"([A-Z][a-z]+|[Tt]he (?:bald eagle|[a-z]+)|someone|something|they|it) "
        r"(?:(?:is|are) (not )?([a-z]+)|((?:does|do) not )?([a-z]+) the (bald eagle|[a-z]+))",
        text,
    )
    require(match, "Unrecognized literal")
    subject, neg, attr, rel_neg, verb, target = match.groups()
    subject = {"it": "something", "they": "someone"}.get(subject, subject)
    subject = re.sub("^[Tt]he ", "", subject)
    if attr:
        predicate, obj = "is", attr
    else:
        predicate = verb if verb in RELATIONS else verb + "s"
        require(predicate in RELATIONS, "Unrecognized predicate")
        obj = target
    polarity = ("~" if condition else "-") if neg or rel_neg else "+"
    return Literal(subject, predicate, obj, polarity)


def parse(sentence: str) -> Clause:
    require(sentence.endswith("."), "Missing sentence boundary")
    sentence = sentence[:-1]
    if sentence.startswith("If "):
        conditions, conclusion = sentence[3:].split(" then ")
        body = []
        for text in conditions.split(" and "):
            if re.fullmatch("(?:not )?[a-z]+", text):
                require(body and body[0].predicate == "is", "Unexpected ellipsis")
                text = body[0].subject + " is " + text
            body.append(literal(text, condition=True))
        return Clause(tuple(body), literal(conclusion))
    generic = re.fullmatch(
        r"(?:[Aa]ll )?([A-Za-z]+(?:, [a-z]+)?) (things|people) are (not )?([a-z]+)", sentence
    )
    if generic:
        adjectives, noun, negated, result = generic.groups()
        variable = "someone" if noun == "people" else "something"
        return Clause(
            tuple(Literal(variable, "is", x, "+") for x in adjectives.lower().split(", ")),
            Literal(variable, "is", result, "-" if negated else "+"),
        )
    fact = literal(sentence)
    require(fact.subject not in VARIABLES, "Ungrounded fact")
    return Clause((), fact)


def entities(clauses: Iterable[Clause]) -> set[str]:
    return {
        name
        for body, head in clauses
        for x in (*body, head)
        for name in ((x.subject,) if x.predicate == "is" else (x.subject, x.obj))
        if name not in VARIABLES
    }


def ground(clauses: Iterable[Clause], names: set[str]) -> set[Clause]:
    grounded = set()
    for body, head in clauses:
        variables = {x.subject for x in (*body, head)} & VARIABLES
        if not variables:
            grounded.add(Clause(body, head))
            continue
        require(len(variables) == 1 and any(x.subject in variables for x in body), "Bad binding")
        for name in names:
            literals = [
                x._replace(subject=name) if x.subject in variables else x for x in (*body, head)
            ]
            grounded.add(Clause(tuple(literals[:-1]), literals[-1]))
    return grounded


def closure(program: set[Clause]):
    """Return least positive consequences and explicit negatives, or a source defect.

    Stratify each grounded atom by signed dependence. Negative conclusions provide
    consistency constraints. Only failure to derive the positive atom enables NAF.
    """
    positive = [c for c in program if c.head.polarity == "+"]
    ranks = {x.atom: 0 for body, head in program for x in (*body, head)}
    # Each negated condition requires a strictly lower stratum. If relaxation
    # continues through |atoms| passes there is a cycle through negation.
    for _ in range(len(ranks)):
        changed = False
        for body, head in positive:
            for x in body:
                bound = ranks[x.atom] + (x.polarity == "~")
                if ranks[head.atom] < bound:
                    ranks[head.atom] = bound
                    changed = True
        if not changed:
            break
    else:
        return "negative_cycle", set(), set()

    known = set()

    def enabled(body):
        return all((x.atom in known) == (x.polarity == "+") for x in body)

    for level in sorted(set(ranks.values())):
        rules = [c for c in positive if ranks[c.head.atom] == level]
        while True:
            before = len(known)
            known.update(head.atom for body, head in rules if enabled(body))
            if len(known) == before:
                break
    negative = {h.atom for b, h in program if h.polarity == "-" and enabled(b)}
    return ("contradiction" if known & negative else None), known, negative


@dataclass(frozen=True)
class Theory:
    """The complete object available to ranking. No annotations or question positions."""

    identity: str
    source: str
    questions: tuple[str, ...]
    clauses: tuple[Clause, ...]


def item_id(theory: Theory, query: str) -> str:
    return "ruletaker-" + digest(["original/depth-3/train", theory.identity, query])[:32]


def source_check(name: str, context: str, questions: tuple[str, ...]):
    """Use the actual source and queries alone to check the theory."""
    require(re.fullmatch(r"(?:Att|Rel)(?:Neg|Noneg)-D3-[0-9]+", name), "Wrong theory ID")
    require(re.fullmatch(r"[A-Za-z ,.]+[.]", context), "Invalid source")
    clauses = tuple(parse(s + ".") for s in context[:-1].split(". "))
    require(any(c.body for c in clauses) and any(not c.body for c in clauses), "Empty theory")
    require(questions and len(questions) == len(set(questions)), "Empty or duplicate question")
    queries = tuple(parse(q) for q in questions)
    names = entities(clauses)
    require(
        names and entities(queries) <= names and not any(q.body for q in queries),
        "Question outside the theory domain",
    )
    issue, known, _ = closure(ground(clauses, names))
    return Theory(name, context, questions, clauses), queries, issue, known


def inspect_pair(record, metadata, audit: Counter):
    """Ingestion only. Any validation mismatch stops the entire run, never drops a row."""
    theory, queries, issue, known = source_check(
        record["id"], record["context"], tuple(q["text"] for q in record["questions"])
    )
    require(metadata["id"] == theory.identity, "Mismatched theory")
    facts, rules = metadata["triples"], metadata["rules"]
    require(
        len(facts) == metadata["NFact"] and len(rules) == metadata["NRule"],
        "Inconsistent statement counts",
    )
    statements = [*facts.values(), *rules.values()]
    order = record["meta"]["sentenceScramble"]
    require(sorted(order) == list(range(1, len(statements) + 1)), "Invalid permutation")
    scrambled = [statements[i - 1] for i in order]
    require(theory.source == " ".join(s["text"] for s in scrambled), "Source rendering changed")
    for clause, statement in zip(theory.clauses, scrambled, strict=True):
        require(clause.form() == statement["representation"], "Source meaning changed")
    audit["theories"] += 1
    audit["theory_maxD_above_three"] += metadata["maxD"] > 3
    audit["questions"] += len(queries)
    audit["theories_with_QDep_above_three"] += any(
        q["QDep"] > 3 for q in metadata["questions"].values()
    )
    if issue:
        audit[issue + "_theories"] += 1
        audit[issue + "_questions"] += len(queries)

    keys = {}
    require(len(queries) == len(metadata["questions"]), "Question count mismatch")
    for i, (raw, clause) in enumerate(zip(record["questions"], queries, strict=True), 1):
        question = metadata["questions"][f"Q{i}"]
        require(
            raw["id"] == f"{theory.identity}-{i}"
            and raw["text"] == question["question"]
            and clause.form() == question["representation"],
            "Question identity or meaning changed",
        )
        label = raw["label"]
        require(type(label) is bool and label is question["answer"], "Invalid binary label")
        audit["questions_QDep_above_three"] += question["QDep"] > 3
        if issue:
            continue
        audit["verified_questions_QDep_above_three"] += question["QDep"] > 3
        positive = clause.head.atom in known
        require(label == (positive == (clause.head.polarity == "+")), "Closed-world mismatch")
        keys[item_id(theory, raw["text"])] = int(label)
        audit["verified_questions"] += 1
    return (None if issue else theory), keys


def ingest(path: Path):
    with path.open("rb") as fp:
        require(hashlib.file_digest(fp, "sha256").hexdigest() == SHA256, "Archive mismatch")
    with ZipFile(path) as release:
        data = []
        for name, expected in MEMBERS.items():
            filename = f"{ROOT}/{name}"
            require(release.namelist().count(filename) == 1, "Missing or ambiguous member")
            raw = release.read(filename)
            require(hashlib.sha256(raw).hexdigest() == expected, "Member mismatch")
            if name.endswith(".jsonl"):
                data.append(raw.splitlines())

    theories, keys, seen = [], {}, set()
    audit = Counter(negative_cycle_theories=0, contradiction_theories=0)
    for raw, meta in zip(*data, strict=True):
        record = json.loads(raw)
        require(record["id"] not in seen, "Duplicate theory ID")
        seen.add(record["id"])
        theory, labels = inspect_pair(record, json.loads(meta), audit)
        if theory is not None:
            theories.append(theory)
            keys.update(labels)
    require(
        len(seen) == 4859
        and audit["questions"] == 70108
        and len(keys) == audit["verified_questions"],
        "Unexpected training release inventory",
    )
    return theories, keys, dict(audit)


def shingles(source: str):
    tokens = re.findall(r"[^\W_]+", normalize("NFKC", source).casefold())
    return {tuple(tokens[i : i + 5]) for i in range(max(1, len(tokens) - 4))}


def statements(theory: Theory):
    """Order-free facts and rules, ignoring variable spelling and conjunction order."""

    def canonical(x):
        return ("_" if x.subject in VARIABLES else x.subject, x.predicate, x.obj, x.polarity)

    return {(tuple(sorted(map(canonical, c.body))), canonical(c.head)) for c in theory.clauses}


def near_pairs(sets):
    """Complete Jaccard search at .65, with primary links at .80.

    A match with a set no larger than A must share at least ceil(.65 |A|)
    elements. At least one must appear in any prefix of |A| - ceil(.65 |A|) + 1.
    """
    frequencies = Counter(token for group in sets for token in group)
    postings = defaultdict(list)
    for i in sorted(range(len(sets)), key=lambda j: len(sets[j])):
        left = sets[i]
        require(bool(left), "Empty similarity set")
        minimum = (13 * len(left) + 19) // 20
        prefix = sorted(left, key=lambda x: (frequencies[x], x))[: len(left) - minimum + 1]
        for j in sorted(
            {j for token in prefix for j in postings[token] if len(sets[j]) >= minimum}
        ):
            intersection = len(left & sets[j])
            union = len(left) + len(sets[j]) - intersection
            if 20 * intersection >= 13 * union:
                yield min(i, j), max(i, j), 5 * intersection >= 4 * union
        for token in left:
            postings[token].append(i)


def render(source, query):
    return f"{INSTRUCTIONS}\n\nFacts and rules:\n{source}\n\nStatement: {query}"


def select(theories: list[Theory]):
    """No key argument. Rank components first, then distinct eligible tasks within each."""
    parents = list(range(len(theories)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    loose = set()
    counts = {}
    for name, sets in (
        ("shingles", [shingles(t.source) for t in theories]),
        ("clauses", [statements(t) for t in theories]),
    ):
        counts[f"{name}_pairs_at_080"] = 0
        counts[f"{name}_pairs_at_065"] = 0
        for i, j, primary in near_pairs(sets):
            counts[f"{name}_pairs_at_065"] += 1
            if primary:
                counts[f"{name}_pairs_at_080"] += 1
                x, y = find(i), find(j)
                parents[max(x, y)] = min(x, y)
            else:
                loose.add((i, j))

    components = defaultdict(list)
    for i, theory in enumerate(theories):
        components[find(i)].append(theory)
    gids = {
        i: "ruletaker-group-"
        + digest(["original/depth-3/train", sorted(t.identity for t in ts)])[:32]
        for i, ts in components.items()
    }
    links = sorted(
        {tuple(sorted((gids[find(i)], gids[find(j)]))) for i, j in loose if find(i) != find(j)}
    )
    ranked = []
    for i, group in sorted(gids.items(), key=lambda pair: digest([SEED, "group", CORPUS, pair[1]])):
        choices = {}
        for theory in components[i]:
            for query in theory.questions:
                uid = item_id(theory, query)
                key = (theory.source, query)
                choices[key] = min(uid, choices.get(key, uid))
        (source, query), uid = min(
            choices.items(), key=lambda pair: digest([SEED, "item", CORPUS, group, pair[1]])
        )
        ranked.append(
            {
                "id": uid,
                "group": group,
                "corpus": CORPUS,
                "source": source,
                "query": query,
                "task": render(source, query),
            }
        )
    for field in ("group", "id", "task"):
        require(len({r[field] for r in ranked}) == len(ranked), "Duplicate selection")
    counts.update(
        eligible_theories=len(theories),
        ranked_groups=len(ranked),
        additional_links=len(links),
        max_task_bytes=max(len(row["task"].encode()) for row in ranked),
    )
    return ranked, links, counts


def stage(root: Path, rows, links, audit, keys):
    """Create a fresh staging area and a disjoint local key. Never reopen a key."""
    for row in rows:
        require(
            set(row) == {"id", "group", "corpus", "task", "source", "query"}
            and all(isinstance(v, str) and v for v in row.values())
            and row["corpus"] == CORPUS
            and row["task"] == render(row["source"], row["query"])
            and type(keys.get(row["id"])) is int
            and keys[row["id"]] in (0, 1),
            "Invalid staging row",
        )

    directory = root / "staging" / CORPUS
    key_path = root / "keys" / f"{CORPUS}.jsonl"
    require(not key_path.exists() and not directory.exists(), "Replay requires a fresh destination")
    directory.mkdir(mode=0o700, parents=True)
    key_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    inputs = "".join(encode(row) + "\n" for row in rows).encode()
    sensitivity = (encode(links) + "\n").encode()
    audit = {
        **audit,
        "inputs_sha256": hashlib.sha256(inputs).hexdigest(),
        "source_links_sha256": hashlib.sha256(sensitivity).hexdigest(),
    }
    with os.fdopen(os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as fp:
        for uid in sorted(row["id"] for row in rows):
            fp.write(encode({"id": uid, "label": keys[uid]}) + "\n")
    (directory / "inputs.jsonl").write_bytes(inputs)
    (directory / "source_links.json").write_bytes(sensitivity)
    (directory / "audit.json").write_text(json.dumps(audit, sort_keys=True, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=BASE / "dev" / CORPUS / ARCHIVE)
    parser.add_argument("--root", type=Path, default=BASE)
    args = parser.parse_args()
    theories, keys, checks = ingest(args.archive)
    rows, links, counts = select(theories)
    audit = {
        "url": URL,
        "version": ROOT,
        "archive_sha256": SHA256,
        "member_sha256": MEMBERS,
        "corpus": CORPUS,
        "seed": SEED,
        "ingestion": checks,
        "grouping": counts,
    }
    print(encode(stage(args.root, rows, links, audit, keys)))


if __name__ == "__main__":
    main()
