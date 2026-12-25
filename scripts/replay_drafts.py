"""Recreate the draft pilot from saved log probabilities without a model."""

import argparse
import csv
from hashlib import sha256
from itertools import batched
from pathlib import Path
from statistics import mean

import crossover_io as io
import draft_trial as trial
from draft_analysis import analyze

from fluoroscope.reviewer.data import jsonl, read_rows

PIN = "47bf5fc170f351b1e7084508bef937ab6020792d1d5616df27ddc85847b209b7"


def verify(folder, receipt_digest, *, private=False):
    plan = trial.verify((folder / "plan.json").read_bytes(), PIN)
    gpu = folder / "gpu"
    if io.sha(gpu / io.RECEIPT) != receipt_digest:
        raise ValueError("Unexpected receipt")
    receipt = io.read(gpu / io.RECEIPT)
    if receipt["plan"] != PIN:
        raise ValueError("Unexpected plan")
    for item in ["summary.json", *(f"{k}/predictions.jsonl" for k in trial.ARMS)]:
        if io.sha(gpu / item) != receipt["files"][item]:
            raise ValueError(f"Changed results in {item}")
    if private:
        actual = io.inventory(gpu)
        actual.pop(io.RECEIPT)
        if (
            actual != receipt["files"]
            or io.inventory(folder / "inputs") != plan["inputs"]
            or io.inventory(folder / "source") != plan["sources"]
        ):
            raise ValueError("Incomplete archive")
    summary = io.read(gpu / "summary.json")
    if summary["plan"] != PIN or set(summary["fits"]) != set(trial.ARMS):
        raise ValueError("Missing fit")
    init = set()
    for name, info in summary["fits"].items():
        if info["performance"]["predictions"]["examples"] != 1728:
            raise ValueError("Incorrect evaluation coverage")
        if name != "base":
            init.add(info["initial_sha256"])
            if len(info["losses"]) != 60 or set(info["adapters"]) != set(
                plan["config"]["steps"]
            ):
                raise ValueError("Incomplete training")
            for stage, files in info["adapters"].items():
                for file, digest in files.items():
                    if digest != receipt["files"][f"{name}/{stage}/{file}"]:
                        raise ValueError("Inconsistent adapter digest")
    if len(init) != 1:
        raise ValueError("Mismatched initializations")
    groups = trial.generate()
    if trial.audit(groups) != plan["audit"]:
        raise ValueError("Different shortcut audit")
    for name, rows in groups.items():
        if sha256(jsonl(rows)).hexdigest() != plan["inputs"][f"{name}.jsonl"]:
            raise ValueError(f"Different {name} cases")
    scores = {k: read_rows(gpu / k / "predictions.jsonl") for k in trial.ARMS}
    return groups["eval"], scores


def edges(panel, scores):
    """Additional behavior on quartets, holding the report fixed at NONE."""
    for name, predictions in scores.items():
        groups = {}
        for unit in batched(zip(panel, predictions, strict=True), 12):
            first = unit[0][0]
            if first["panel"] == "agree":
                continue
            names = [line.split()[1] for line in first["prompt"].splitlines()[3:7]]
            layout = "".join("A" if n == names[0] else "B" for n in names)
            rows = unit[::3]
            if any(r["report"] != "NONE" for r, _ in rows):
                raise ValueError("Unexpected ordering of reports")
            y = [r["truth"] == "YES" for r, _ in rows]
            s = [r["logp_yes"] - r["logp_no"] for _, r in rows]
            v = [x > 0 for x in s]
            right = [a == b for a, b in zip(y, v, strict=True)]
            commit = sum(v[i] != v[i + 1] for i in (0, 2))
            write = sum(v[i] != v[i + 2] for i in (0, 1))
            both = sum(right[i] and right[i + 1] for i in (0, 2))
            if 2 * both != sum(right) - 2 + commit:
                raise ValueError("Commit-pair identity failed")
            interaction = mean(x if t else -x for x, t in zip(s, y, strict=True))
            groups.setdefault(layout, []).append((commit, write, interaction))
        for layout, data in groups.items():
            c, w, d = zip(*data, strict=True)
            yield {
                "arm": name,
                "layout": layout,
                "families": len(data),
                "edges_per_axis": len(data) * 2,
                "commit_flips": sum(c),
                "write_flips": sum(w),
                "signed_truth_nats": mean(d),
                "positive_families": sum(k > 0 for k in d),
            }


def replay(folder, out, receipt_digest, *, private=False):
    panel, scores = verify(folder, receipt_digest, private=private)
    decision = analyze(panel, scores, out)
    data = list(edges(panel, scores))
    with (out / "edges.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    src = trial.ROOT if args.private else trial.DOC / "observations"
    print(
        replay(
            src,
            args.out,
            (trial.DOC / "receipt.sha256").read_text().strip(),
            private=args.private,
        )
    )
