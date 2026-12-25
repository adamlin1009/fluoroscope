"""Count documents and table shapes in SEM-TAB-FACTS manual training inputs."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from xml.parsers import expat
from zipfile import ZipFile

DIGEST = "f03598353de9b8463747d1e39e8b4e5c3ad154e6058cc1d2202826bfe5ba1bae"


def shapes(data):
    """Read only tag names and zero-based row/column extents. Ignore all text."""
    results = []

    def start(tag, attrs):
        if tag == "table":
            results.append([0, 0])
        elif tag == "cell":
            for i, key in enumerate(("row-end", "col-end")):
                results[-1][i] = max(results[-1][i], int(attrs[key]) + 1)

    parser = expat.ParserCreate()
    parser.StartElementHandler = start
    parser.Parse(data, True)
    return results


def inventory(archive):
    if sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the original train_manual_v1.3.2.zip")
    counts = Counter()
    with ZipFile(archive) as source:
        names = [
            k
            for k in source.namelist()
            if re.fullmatch(r"v1\.3\.2/input/[0-9]+\.xml", k)
        ]
        if not names or len(names) != len(set(names)):
            raise ValueError("Missing or duplicate XML document IDs")
        for name in names:
            tables = shapes(source.read(name))
            if any(min(shape) <= 0 for shape in tables):
                raise ValueError(f"Invalid table dimensions in {name}")
            eligible = [(r, c) for r, c in tables if r >= 3 and c >= 4]
            counts["documents"] += 1
            counts["empty_documents"] += not tables
            counts["tables"] += len(tables)
            counts["documents_with_3x4"] += bool(eligible)
            counts["tables_with_3x4"] += len(eligible)
    return dict(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    print(json.dumps(inventory(cli.parse_args().archive), indent=2, sort_keys=True))
