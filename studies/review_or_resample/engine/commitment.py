"""Pre-inference content lock and separate pre-join publication check.

Only the coordinator creates the lock. Verification does not execute any worker or
parse any references. A failed publication check can be retried without inference.
"""

import argparse
import os
import platform
import subprocess
from importlib.metadata import version

from binding import X, V, ROOT, WORK, PILOT, OLD, ALL, NAMES, models, must, deployed
from common import json_read, digest, now, put
from slot_wire import fingerprint

FREEZE = X / "manifests/commitment.json"
PRIOR = "9b680a9af0c470310271654c86f441a6fdd0108a"
RELEASES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "threadpoolctl",
    "transformers",
    "modal",
    "tokenizers",
    "sentencepiece",
    "jinja2",
    "huggingface-hub",
)
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


def relative(f):
    return f.relative_to(ROOT).as_posix()


def preexisting():
    old = [
        PILOT / x for x in ("common.py", "formatting.py", "prompts.py", "seal.py", "models.json")
    ]
    old += [
        OLD / x for x in ("study.py", "nucleus.py", "cuda_nucleus.py", "predictions/joint.json")
    ]
    return old


def files():
    paths = set(preexisting())
    for folder in (X, V):
        for f in folder.rglob("*"):
            part = f.relative_to(folder)
            if (
                f == FREEZE
                or not f.is_file()
                or part.parts[0] in {"predictions", "results", "publication", "report", "paper"}
            ):
                continue
            if any(s.startswith(".") or s == "__pycache__" for s in part.parts):
                continue
            if (
                f.suffix in {".py", ".toml", ".lock", ".bib"}
                or part.parts[0]
                in {
                    "manifests",
                    "protocol",
                    "checks",
                    "models",
                    "sources",
                    "adapters",
                    "reference",
                    "predictor",
                    "evaluation",
                }
                or part.name
                in {
                    "development.md",
                    "estimands.md",
                    "theory.md",
                    "costs.md",
                    "perturbations.md",
                    "preregistration.md",
                    "design.md",
                }
            ):
                paths.add(f)
    return sorted(paths)


def contents():
    return {relative(f): digest(f) for f in files()}


def references():
    # Raw SHA only. No deserialization. Checksums anchored before any acquisitions.
    return {c: digest(WORK / "keys" / (c + ".jsonl")) for c in (*ALL, "stints_pairs")}


def environment():
    return dict(
        python=platform.python_version(),
        packages={p: version(p) for p in RELEASES},
        threads={p: os.getenv(p) for p in THREADS},
    )


def published(path):
    """The local file must match the first public addition to this branch."""
    name = relative(path)
    created = git(
        "log", "--reverse", "--diff-filter=A", "--format=%H", "HEAD", "--", name
    ).splitlines()
    must(len(created) == 1, "Missing or recreated public commitment " + name)
    local = git("hash-object", name)
    must(
        local == git("rev-parse", created[0] + ":" + name) == git("rev-parse", "HEAD:" + name),
        "Amended commitment",
    )
    remote = git("ls-remote", "--exit-code", "origin", "refs/heads/main").split()[0]
    git("merge-base", "--is-ancestor", created[0], remote)
    return created[0]


def lock():
    from scheduling import receipt

    must(not FREEZE.exists(), "Already frozen")
    for part in ("evaluation", "probe"):
        must(not (WORK / "private" / part).exists(), "Acquisition records already exist")
    must(not (X / "predictions").exists(), "Earlier predictions")
    code = contents()
    missing = set(code) - set(git("ls-files", "studies").splitlines())
    must(not missing, "Uncommitted inputs " + str(sorted(missing)[:5]))
    must(not git("status", "--porcelain", "--", relative(X), relative(V)), "Uncommitted study work")
    must(
        not git("diff", "--name-only", PRIOR, "--", relative(OLD), relative(PILOT)),
        "Earlier study changed",
    )
    git("merge-base", "--is-ancestor", PRIOR, "HEAD")
    must(
        git("rev-parse", "HEAD") == git("ls-remote", "origin", "refs/heads/main").split()[0],
        "Push checkpoint first",
    )
    must(receipt() == json_read(X / "manifests/scheduling.json"), "Schedule changed")
    bench = json_read(X / "checks/benchmark.json")
    chosen = json_read(X / "manifests/selection.json")
    must(
        bench["tier"] == chosen["tier"] and bench["deploy"] == fingerprint(deployed()),
        "Technical verification differs",
    )
    must(set(bench["environment"]) == set(NAMES), "Incomplete environment")
    e = environment()
    must(
        e["python"].startswith("3.12.") and set(e["threads"].values()) == {"1"},
        "CPU execution settings",
    )
    contract = dict(
        created=now(),
        prior=PRIOR,
        code_commit=git("rev-parse", "HEAD"),
        files=code,
        implementation=fingerprint(deployed()),
        model_registry=fingerprint(models()),
        host=e,
        environment=bench["environment"],
        image=bench["image"],
        references=references(),
        tier=chosen["tier"],
        population=chosen["selected"],
        seed=730109,
        replicates=10000,
        primary=[
            "five_task.equal_writers.all20.review_minus.sample6.correct",
            "olmo.new.10.value_minus_risk.correct",
        ],
    )
    put(FREEZE, contract)
    return contract


def verify(online=True):
    d = json_read(FREEZE)
    if online:
        approved = published(FREEZE)
        must(git("rev-parse", approved + "^") == d["code_commit"], "Unexpected prefreeze history")
    must(contents() == d["files"], "Changed study implementation or protocol")
    must(
        d["implementation"] == fingerprint(deployed())
        and d["model_registry"] == fingerprint(models()),
        "Model or code drift",
    )
    must(d["host"] == environment(), "Host drift")
    return d


def windows_for(part, names, limit):
    """Bound each recovery as tightly as the original scheduled job."""
    doc = json_read(X / "checks/benchmark.json")
    allowed = doc["tiers"][str(doc["tier"])]["by_job"]
    result = {}
    for m in names:
        key = m + ("_probe" if part == "probe" else "")
        duration = allowed[key]["limit"]
        result[m] = duration if limit is None else limit
        must(300 <= result[m] <= duration, "Duration above declared worker cutoff")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("lock", "verify", "offline"))
    a = cli.parse_args().action
    record = lock() if a == "lock" else verify(a == "verify")
    print("Study", fingerprint(record), "files", len(record["files"]), "tier", record["tier"])
