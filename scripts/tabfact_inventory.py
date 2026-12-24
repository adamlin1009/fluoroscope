"""Count TabFact training statements and distinct training table IDs.

Run python -I -S scripts/tabfact_inventory.py DIR with data/train_id.json and
tokenized_data/train_examples.json from wenhuchen/Table-Fact-Checking revision
2ab782ba42b5808076ac91fec846473aa5315a79 saved side by side in DIR.

Count every statement position, including duplicates. A statement can match
multiple keywords, once each. The combined screen counts it once. A keyword
must precede "than" without intervening .?!; punctuation, ignoring case.

single_text_rhs additionally requires exactly one listed comparative and one
"than" in the whole statement. From "than" to the next .?!; or end, require
an ASCII letter and exclude numeric characters and the number words below.
This drops names containing digits and can retain pronouns, vague quantities,
or unlisted number words. It does not establish two named candidates, a shared
numeric attribute, correct labels, eligibility, or independent sources.
On the pinned files, 4,506 of 10,807 broad matches remain, covering 2,065
of the 4,797 tables with a broad match.
"""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

SHA256 = {
    "train_id.json": "8ed3f935e955e35a2ca26c2f16efc11b6299ef676a0cc2f806092fcb9c4bbded",
    "train_examples.json": "6526a02bbec3192ac224d0257cd1f70225943f4c2be4b14587c236372caa27a1",
}
TABLE_ID = re.compile(r"[0-9]+-[0-9]+-[0-9]+\.html\.csv")
KEYWORDS = [
    "higher",
    "lower",
    "greater",
    "less",
    "more",
    "fewer",
    "larger",
    "smaller",
    "better",
    "worse",
    "longer",
    "shorter",
    "faster",
    "slower",
    "older",
    "younger",
    "earlier",
    "later",
    "taller",
    "heavier",
    "newer",
    "bigger",
    "farther",
    "further",
]
WORD = re.compile(r"\b(?:" + "|".join(KEYWORDS) + r")\b", re.IGNORECASE)
# A lookahead keeps overlapping keyword matches leading to the same "than".
COMPARISON = re.compile(WORD.pattern + r"(?=[^.?!;]*?\bthan\b)", re.IGNORECASE)
THAN = re.compile(r"\bthan\b", re.IGNORECASE)
NUMBER_WORD = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|"
    r"billion|trillion|dozen|half|quarter)\b",
    re.IGNORECASE,
)


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _read(directory, filename):
    data = (directory / filename).read_bytes()
    if sha256(data).hexdigest() != SHA256[filename]:
        raise ValueError(f"SHA-256 mismatch for {filename}")
    return json.loads(data, object_pairs_hook=_unique_keys)


def _records(directory):
    ids = _read(directory, "train_id.json")
    examples = _read(directory, "train_examples.json")
    if (
        not isinstance(ids, list)
        or not ids
        or not all(isinstance(k, str) and TABLE_ID.fullmatch(k) for k in ids)
        or len(ids) != len(set(ids))
        or not isinstance(examples, dict)
        or set(ids) != examples.keys()
    ):
        raise ValueError("Invalid, duplicate or unmatched training IDs")

    for key in ids:
        item = examples[key]
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError("Invalid training record")
        statements, labels, title = item
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(statements, list)
            or not statements
            or not all(isinstance(s, str) and s.strip() for s in statements)
            or not isinstance(labels, list)
            or len(statements) != len(labels)
            or not all(type(label) is int and label in (0, 1) for label in labels)
        ):
            raise ValueError("Invalid training statements, labels or title")
        for index, statement in enumerate(statements):
            yield key, index, statement, labels[index]


def _screens(statement):
    yield "all"
    keywords = {m[0].lower() for m in COMPARISON.finditer(statement)}
    if not keywords:
        return
    yield "explicit_comparison"
    yield from keywords
    than = list(THAN.finditer(statement))
    if len(than) != 1 or len(WORD.findall(statement)) != 1:
        return
    rhs = re.split(r"[.?!;]", statement[than[0].end() :], maxsplit=1)[0]
    if (
        re.search("[a-zA-Z]", rhs)
        and not any(c.isnumeric() for c in rhs)
        and not NUMBER_WORD.search(rhs)
    ):
        yield "single_text_rhs"


def candidates(directory: Path):
    """Yield (table_id, zero-based statement index, text, label) in train ID order."""
    for record in _records(directory):
        if "single_text_rhs" in _screens(record[2]):
            yield record


def inventory(directory: Path):
    """Return aggregate rows in a fixed order, including absent keywords."""
    counts = Counter()
    tables = defaultdict(set)
    for key, _, statement, label in _records(directory):
        for screen in _screens(statement):
            counts[screen, label] += 1
            tables[screen, label].add(key)
    rows = []
    for screen in ("all", "explicit_comparison", "single_text_rhs", *KEYWORDS):
        zero, one = tables[screen, 0], tables[screen, 1]
        rows.append(
            {
                "screen": screen,
                "statements_0": counts[screen, 0],
                "statements_1": counts[screen, 1],
                "statements_any": counts[screen, 0] + counts[screen, 1],
                "tables_0": len(zero),
                "tables_1": len(one),
                "tables_both": len(zero & one),
                "tables_any": len(zero | one),
            }
        )
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -I -S scripts/tabfact_inventory.py DIR")
    rows = inventory(Path(sys.argv[1]))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
