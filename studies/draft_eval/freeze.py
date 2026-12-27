"""Bind every executable study file to a committed, pre-inference receipt."""

import platform
import subprocess
from importlib.metadata import version

from study import HERE, ROOT, PILOT, P, MODELS, SIZES, SEAL, PROPOSAL, pilot_lock, sources, must
from common import digest, json_read, now, put
from collect import implementation, folder
from wire import fingerprint
from allocation import SEED, B
from budget import CEILING, RATES, TAIL, HOLD

FROZEN = HERE / "frozen.json"
BRIDGE = "c91bb92b255d7b302018fcf129146eb3627e382b"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


def committed(paths, rev="HEAD"):
    """Require exact file contents, including untracked additions to executable directories."""
    rel = [str(p.relative_to(ROOT)) for p in paths]
    must(all(p.is_file() and not p.is_symlink() for p in paths), "Missing or linked study file")
    ids = git("hash-object", "--no-filters", *rel).splitlines()
    tree = git("ls-tree", "-r", rev, "--", *rel)
    found = {x.split("\t", 1)[1]: x.split("\t", 1)[0].split()[-1] for x in tree.splitlines()}
    must(found == dict(zip(rel, ids, strict=True)), f"Uncommitted or changed files at {rev}")


def inputs():
    paths = []
    for pat in (
        "*.py",
        "audits/*.py",
        "tests/*.py",
        "bridge/*.json",
        "bridge/*.md",
        "preregistration.md",
        "execution.md",
        "pyproject.toml",
        "uv.lock",
        "checks/preflight.json",
        "checks/rehearsal.json",
        "checks/assessment.md",
    ):
        found = sorted(HERE.glob(pat))
        must(found, "Missing freeze input " + pat)
        paths.extend(found)
    paths.extend(P / k for k in ["manifest.json", "environment.json", "choice.json", "sizes.json"])
    paths.extend(P / (t + ".proposed.jsonl") for t in SIZES)
    paths.extend(
        PILOT / n
        for n in ["protocol.md", "models.json", "frozen/v2.json", "reference/fluoroscope_drafts.py"]
    )
    return paths


def expected():
    p = HERE / "bridge"
    decision = json_read(p / "decision.json")
    d = json_read(p / "format-audit.json")
    s = json_read(p / "summary.json")
    must(
        decision["inputs"] == {k: digest(p / k) for k in ("summary.json", "format-audit.json")}
        and decision["failed_calls"] == d["failures_digest"]
        and decision["receipts"] == d["sources"]
        and decision["result"] == "preserve_deferrals"
        and decision["hardware"] == "L40S",
        "No technical clearance",
    )
    must(
        decision["software"] == s["code"] == implementation() and len(s["replay"]) == 2,
        "Worker or replay",
    )
    env = {m: fingerprint(json_read(p / (m + ".environment.json"))) for m in MODELS}
    for m in MODELS:
        check = s["models"][m]
        must(
            check["check"]["env"] == env[m]
            and check["check"]["items"] == 48
            and check["image"] == s["image"],
            "Unverified environment",
        )
    audit = json_read(HERE / "checks/preflight.json")
    rehearsed = json_read(HERE / "checks/rehearsal.json")
    must(
        audit["pass"]
        and audit["rehearsal"] == digest(HERE / "checks/rehearsal.json")
        and rehearsed["sizes"] == SIZES
        and rehearsed["passed"],
        "Review incomplete",
    )
    pilot = pilot_lock()
    return dict(
        proposal=PROPOSAL,
        bridge=BRIDGE,
        worker=s["code"],
        image=s["image"],
        environment=env,
        pilot_seal=SEAL,
        rosters={t: pilot["tasks"][t]["sha256"] for t in SIZES},
        sizes=SIZES,
        budget=dict(ceiling=CEILING, rates=RATES, hold=HOLD, tail=TAIL, attempts_at_most=3),
        resampling=dict(replicates=B, seed=SEED),
        study_seed=pilot["seed"],
        pooled="gemma",
        files={str(f.relative_to(ROOT)): digest(f) for f in inputs()},
    )


def host():
    return dict(
        python=platform.python_version(),
        system=platform.system(),
        release=platform.release(),
        arch=platform.machine(),
        packages={
            k: version(k)
            for k in (
                "modal",
                "numpy",
                "scipy",
                "matplotlib",
                "tokenizers",
                "jinja2",
                "transformers",
                "sentencepiece",
                "huggingface-hub",
            )
        },
    )


def verify():
    committed([FROZEN])
    lock = json_read(FROZEN)
    must(lock["frozen"] == expected(), "Protocol, environment or implementation diverged")
    must(
        lock["host"]["python"] == host()["python"]
        and lock["host"]["packages"] == host()["packages"],
        "Local dependencies diverged",
    )
    must(git("merge-base", lock["committed"], "HEAD") == lock["committed"], "Wrong lineage")
    return lock["frozen"]


def create():
    must(
        not FROZEN.exists() and not any(folder("evaluation", m).exists() for m in MODELS),
        "Already started",
    )
    committed(inputs())
    committed([HERE / "preregistration.md", HERE / "execution.md"], PROPOSAL)
    committed([p for p in inputs() if p.parent == HERE / "bridge"], BRIDGE)
    must({t: len(v) for t, v in sources("evaluation").items()} == SIZES, "Invalid roster")
    contents = expected()
    put(
        FROZEN,
        dict(timestamp=now(), host=host(), committed=git("rev-parse", "HEAD"), frozen=contents),
    )
    print("Commit this receipt before inference", digest(FROZEN))


if __name__ == "__main__":
    create()
