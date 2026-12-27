"""Local hash commitments, with the branch and earlier research records untouched."""

import argparse
import platform
import subprocess
import sys

from common import HERE, digest, json_read, now, put
from roster import COHORT, ROOT, SEAL, VERSION

EXACT = (
    "pyproject.toml",
    "uv.lock",
    "models.json",
    "upstream.json",
    "supplied.sha256",
    "intake.json",
    "context.json",
    "protocol.md",
    "protocol-v1.md",
    "frozen/v1.json",
    "frozen/v1.code.zip",
    "frozen/format-trial.json",
    "format_trial.py",
    "format_trial.json",
    "results/v1/quarantine.json",
    "reference/fluoroscope_drafts.py",
    "common.py",
    "engine.py",
    "formatting.py",
    "weights.py",
    "prompts.py",
    "audit_inputs.py",
    "source_check.py",
    "source_check.json",
    "source_links.json",
    "sources.py",
    "design.py",
    "fixture.py",
    "roster.py",
    "seal.py",
    "pilot.py",
    "diagnosis.py",
    "size_and_choose.py",
    "run.sh",
)


def receipts():
    paths = [HERE / name for name in EXACT]
    for pattern in ("rosters/*/*.jsonl", "checksums/*.json", "tests/test_*.py"):
        paths.extend(sorted(HERE.glob(pattern)))
    if not any(p.name.startswith("test_") for p in paths):
        raise ValueError("Missing tests")
    return {str(f.relative_to(HERE)): digest(f) for f in paths}


def check():
    frozen = json_read(SEAL)
    if frozen["version"] != VERSION or frozen["cohort"] != COHORT or frozen["files"] != receipts():
        raise RuntimeError("The pilot code or input roster changed. Do not infer.")
    return digest(SEAL)


def freeze():
    if SEAL.is_file() or ROOT.exists():
        raise FileExistsError("Only new study versions can be sealed")
    put(
        SEAL,
        {
            "version": VERSION,
            "cohort": COHORT,
            "timestamp": now(),
            "files": receipts(),
            "python": sys.version,
            "platform": platform.platform(),
            "base_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
            ).strip(),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--create", action="store_true")
    if p.parse_args().create:
        freeze()
    print("Seal", check())
