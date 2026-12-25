"""Non-executing structural screen of the December 2025 arXiv tables training file."""

import argparse
import hashlib
import itertools
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq

DIGEST = "2815d5aea47493358e41b75f2f0eadd9a5ec54f3beaf99101409aca3f82b4f2a"
WRAP = re.compile(
    r"\\(?:textbf|textit|mathrm|mathbf|emph|underline|text|mathit)\{([^{}]*)\}"
)
NUMBER = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(\\?%)?")
LABEL = re.compile(r"[A-Za-z]{2,}")
RULE = re.compile(r"\\(?:hline|toprule|midrule|bottomrule)\b")


def clean(text):
    for _ in range(3):
        text = WRAP.sub(r"\1", text)
    return " ".join(text.replace("$", "").strip(" {}").split())


def grid(source):
    """Accept only one plain tabular environment and unambiguous row boundaries."""
    tab = re.fullmatch(
        r"\s*\\begin\{tabular\}(?:\[[tbc]\])?\s*\{[lrc|\s]+\}(.*?)\\end\{tabular\}\s*",
        source,
        re.DOTALL,
    )
    if not tab or re.search(
        r"\\(?:multirow|multicolumn|begin|end)\b|\\&|(?<!\\)%", tab[1]
    ):
        return []
    parts = re.split(r"\\\\(?:\[[^]]*\])?", RULE.sub("", tab[1]))
    rows = [[clean(cell) for cell in s.split("&")] for s in parts if s.strip()]
    if (
        len(rows) < 3
        or len(rows[0]) < 4
        or any(len(row) != len(rows[0]) for row in rows)
    ):
        return []
    return rows


def number(cell):
    match = NUMBER.fullmatch(cell)
    return (Decimal(match[1]), bool(match[2])) if match else None


def candidate(rows):
    """Look for opposite inequalities, without inferring better or worse."""
    headers = [c.casefold() for c in rows[0][1:]]
    if len(set(headers)) != len(headers) or not all(map(LABEL.search, headers)):
        return False
    data = [
        (r[0].casefold(), list(map(number, r[1:])))
        for r in rows[1:]
        if LABEL.search(r[0])
    ]
    for (a, x), (b, y) in itertools.combinations(data, 2):
        if a == b:
            continue
        wins = [
            u[0] > v[0]
            for u, v in zip(x, y, strict=True)
            if u and v and u[1] == v[1] and u[0] != v[0]
        ]
        if len(wins) >= 3 and any(wins) and not all(wins):
            return True
    return False


def inventory(path, candidates=None):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the pinned arxiv-latex-tables-43k training Parquet")
    stages = defaultdict(set)
    for batch in pq.ParquetFile(path).iter_batches(
        columns=["table_id", "complexity", "tabular"], batch_size=1024
    ):
        for r in batch.to_pylist():
            key = r["table_id"]
            if not re.fullmatch(r"2512\.\d{5}_table_\d+", key) or key in stages["all"]:
                raise ValueError("Malformed or duplicate table ID")
            stages["all"].add(key)
            if r["complexity"] == "simple":
                stages["simple"].add(key)
                rows = grid(r["tabular"])
                if rows:
                    stages["grid"].add(key)
                    if candidate(rows):
                        stages["candidate"].add(key)
                        if candidates is not None:
                            candidates[key] = rows
    return {
        k: {"tables": len(keys), "papers": len({i.split("_table_")[0] for i in keys})}
        for k, keys in stages.items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train", type=Path)
    print(json.dumps(inventory(cli.parse_args().train), indent=2))
