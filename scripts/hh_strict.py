"""Repeat transfer after excluding every ambiguous or non-matching source pair."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from committee_source import read, write
from hh_evaluate import evaluation, verify
from hh_policy import build
from hh_source import DOC


def filter_packet(source, root, omit):
    dest = root / "votes"
    coverage = read(source / "coverage.csv")
    pending = []
    for row in coverage:
        task = row["task"]
        folder = dest / task
        folder.mkdir(parents=True)
        for part in ("pilot", "evaluation"):
            index = read(source / task / (part + "_index.csv"))
            score = read(source / task / (part + "_votes.csv"))
            labels = read(source / task / (part + "_labels.csv"))
            ids = [j for j, r in enumerate(index) if (task, r["id"]) not in omit]
            if any(labels[j]["id"] != index[j]["id"] for j in ids):
                raise ValueError("Mismatched strict comparison")
            row[part] = len(ids)
            row[part + "_clusters"] = len({index[j]["first_sha256"] for j in ids})
            write(folder / (part + "_index.csv"), [index[j] for j in ids])
            write(
                folder / (part + "_votes.csv"),
                (
                    {"model": r["model"], "votes": "".join(r["votes"][j] for j in ids)}
                    for r in score
                ),
            )
            p = folder / (part + "_labels.csv")
            if part == "pilot":
                write(p, [labels[j] for j in ids])
            else:
                pending.append((p, [labels[j] for j in ids]))
    write(dest / "coverage.csv", coverage)
    build(dest, root / "policies")
    for p, labs in pending:
        write(p, labs)
    return coverage


def replay(out, source=DOC):
    verify(source)
    exception = read(source / "provenance/mismatches.csv")
    omit = {(r["task"], r["id"]) for r in exception}
    if len(omit) != len(exception) or any(r["reason"] == "opposite" for r in exception):
        raise ValueError("Original preference check needs review")
    with TemporaryDirectory() as td:
        root = Path(td)
        coverage = filter_packet(source / "votes", root, omit)
        summaries = []
        details = []
        for row in coverage:
            task = row["task"]
            result = evaluation(root, task)
            summaries.append(
                {"task": task, "pilot": row["pilot"], **result["summary"][0]}
            )
            details.extend({"task": task, **x} for x in result["intervals"])
        out.mkdir(parents=True)
        write(out / "summary.csv", summaries)
        write(out / "intervals.csv", details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    replay(p.parse_args().out)
