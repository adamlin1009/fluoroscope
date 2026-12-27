"""Check public commitments from a full clone, without a model SDK, credentials or raw data."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import subprocess

from .evidence import ROOT, X, digest, load_file
from .technical import SIZE, QUARTER, WRITERS, require

LOCK = X / "manifests/commitment.json"
P = X / "predictions"
CODE = "2c1665c173513890ee64ffa86fbe232e7da9ecca"
STUDY = "c1e45c5a68ee0a9f2597385ecf7fafcac986d0451c98acf479276057ab35e32d"


def identify(data):
    value = json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return sha256(value.encode()).hexdigest()


def roster(rows, size=SIZE, quarter=QUARTER):
    n, sub, g = Counter(), Counter(), {}
    hashes = set()
    items = set()
    for r in rows:
        task = r["corpus"]
        key = r["group"]
        pair = (task, r["phi"])
        require(r["item"] not in items and r["task_sha256"] not in hashes, "Duplicate input")
        items.add(r["item"])
        hashes.add(r["task_sha256"])
        require(type(r["phi"]) is bool and pair == g.setdefault(key, pair), "Group linkage")
        n[task] += 1
        sub[task] += r["phi"]
    require(n == size and sub == quarter, "Different corpus sizes")
    counts = Counter(task for task, _ in g.values())
    subset = Counter(task for task, yes in g.values() if yes)
    require(
        all(
            v == (3 if g[k][0] == "stints" else 1)
            for k, v in Counter(r["group"] for r in rows).items()
        ),
        "Wrong number of worlds",
    )
    return counts, subset


def committed():
    study = load_file(LOCK)
    require(identify(study) == STUDY and study["code_commit"] == CODE, "Unexpected lock")
    for name, expected in study["files"].items():
        dest = ROOT / name
        require(dest.is_file() and digest(dest) == expected, "Changed frozen file " + name)
    pop = load_file(LOCK.parent / "selection.json")
    table = LOCK.parent / "roster.ndjson"
    require(
        digest(table) == pop["public"] and pop["selected"] == study["population"],
        "Different public roster",
    )
    counts, subset = roster([json.loads(line) for line in table.read_bytes().splitlines()])
    require(counts == pop["groups"] and subset == pop["phi"], "Different group counts")
    print("Matched", len(study["files"]), "frozen files and", sum(counts.values()), "source groups")
    return study


def forecasts():
    doc = load_file(P / "forecasts.json")
    lock = load_file(LOCK)
    require(doc["slots"] == ["w0", "w1", "w2"] and doc["study"] == STUDY, "Different start")
    require(
        {"risk", "value"} <= set(doc["axes"]) and len(set(doc["axes"])) == 28, "Missing forecast"
    )
    require(set(doc["predictions"]) == set(doc["writer_receipts"]) == set(WRITERS), "Writer set")
    require(
        set(doc["frozen"]) == {"projection.npz", "coefficients.json", "features.py", "runtime.py"},
        "Predictor identity",
    )
    for name, h in doc["frozen"].items():
        require(h == lock["files"]["studies/review_value/predictor/" + name], "Changed predictor")
    for row in doc["predictions"].values():
        require(
            row["records"] == sum(SIZE.values()) and row["reordered_exact"] is True, "Forecast size"
        )
    return doc


def sealed(doc):
    bank = load_file(P / "joint.json")
    technical = load_file(P / "technical.json")
    require(
        bank["study"] == STUDY
        and bank["forecasts"] == digest(P / "forecasts.json")
        and bank["technical"] == digest(P / "technical.json"),
        "Joint receipt",
    )
    for name in WRITERS:
        covered = sum(technical["coverage"][f"{c}/{name}"]["eligible"] for c in SIZE)
        require(doc["predictions"][name]["valid"] == covered, "Forecast coverage")
        require(
            doc["writer_receipts"][name] == bank["trace"][f"evaluation_{name}"]["files"],
            "Writer changed",
        )
    return bank


def joined(lock, bank):
    receipt = load_file(X / "results/manifest.json")
    release = receipt["join"]
    require(
        receipt["seed"] == lock["seed"] and receipt["resamples"] == lock["replicates"],
        "Analysis settings",
    )
    require(
        release["study"] == STUDY
        and release["predictions"] == identify(bank)
        and release["audit"] == digest(P / "audit.md"),
        "Join linkage",
    )
    require(
        release["items"] == sum(SIZE.values()) and release["writer_inputs"] == 2 * release["items"],
        "Wrong release size",
    )
    return release["opened"]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def history(paths):
    require(git("rev-parse", "--is-shallow-repository") == "false", "Use full history")
    # Local history, with no remote state or reliance on a wall clock.
    previous = CODE
    for i, folder in enumerate(paths):
        commits = set()
        for f in folder:
            name = f.relative_to(ROOT).as_posix()
            records = git("log", "--format=%H", "HEAD", "--", name).splitlines()
            require(len(records) == 1, "Missing or amended history " + name)
            require(
                git("rev-parse", records[0] + ":" + name) == git("hash-object", name),
                "Changed receipt",
            )
            commits.add(records[0])
        require(len(commits) == 1, "Gates not in same commit")
        step = commits.pop()
        require(previous != step, "Missing checkpoint")
        if i == 0:
            require(git("rev-parse", step + "^") == CODE, "Pre-lock parent")
            paths_at_code = git("ls-tree", "-r", CODE, "--", "studies").splitlines()
            entries = {row.split("\t")[1]: row.split("\t")[0].split()[2] for row in paths_at_code}
            for name in load_file(LOCK)["files"]:
                require(
                    entries.get(name) == git("hash-object", name), "Different pre-lock file " + name
                )
        git("merge-base", "--is-ancestor", previous, step)
        print(step, *(f.name for f in folder))
        previous = step


def audit(stage="results", git_history=True):
    spec = committed()
    forecast = forecasts()
    files = [[LOCK], [P / "forecasts.json"]]
    times = [spec["created"], forecast["created"]]
    if stage != "forecasts":
        bank = sealed(forecast)
        times.append(bank["created"])
        files.append([P / s for s in ("joint.json", "technical.json", "audit.md")])
        if stage == "results":
            times.append(joined(spec, bank))
            files.append([X / "results/manifest.json"])
    dates = list(map(datetime.fromisoformat, times))
    require(
        all(a < b for a, b in zip(dates[:-1], dates[1:], strict=True)),
        "Nonchronological declarations",
    )
    if git_history:
        history(files)
    print("Matched public evidence through", stage)
    print("No independent attestation of actual read times or private record contents.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("forecasts", "joint", "results"), default="results")
    p.add_argument(
        "--without-git", action="store_true", help="Check files only, without commit order"
    )
    args = p.parse_args()
    audit(args.stage, not args.without_git)
