"""Archive a completed reviewer pilot and rebuild its reports without inference."""

import argparse
import json
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from shutil import copy2

import pandas as pd

from .outcome_reversal import analyze_reversal
from .reviewer.analysis import analyze
from .reviewer.run import Study, digest, environment, write_json


def inventory(root):
    files = [root / "plan.json"]
    for folder in ("data", "adapters", "results", "reversal", "analysis", "provenance"):
        files.extend(
            p
            for p in (root / folder).rglob("*")
            if p.is_file() and p.name != ".DS_Store" and "__pycache__" not in p.parts
        )
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(files)}


def capture(study):
    """Preserve exact local sources, including work that was not committed."""
    root = study.root
    path = root / "record.json"
    if not study.pilot or path.exists():
        raise ValueError("Capture requires a completed, unrecorded difficulty pilot")
    for state in study.states:
        for voice in study.variants:
            study.result(state, "dev", voice)
    for stage in ("baseline", "dev"):
        report = root / "analysis" / stage
        if json.loads((report / "study.json").read_text())["plan_sha256"] != study.id:
            raise ValueError("Report belongs to a different plan")
    if not (root / "analysis/dev/effects.csv").is_file():
        raise ValueError("Complete the development analysis before capture")
    if (root / "reversal").exists() and not (
        root / "analysis/reversal/reversal.csv"
    ).is_file():
        raise ValueError("Finish the reversal diagnostic before capturing its files")
    source = root / "provenance/source"
    for file in [
        Path("pyproject.toml"),
        Path("uv.lock"),
        Path(".python-version"),
        *Path("src/fluoroscope").rglob("*.py"),
        Path("tests/test_reviewer.py"),
    ]:
        (source / file.parent).mkdir(parents=True, exist_ok=True)
        copy2(file, source / file)
    for file in ("data.py", "model.py", "run.py", "stats.py", "performance.py"):
        if (
            digest(source / "src/fluoroscope/reviewer" / file)
            != study.plan["environment"]["source_sha256"][file]
        ):
            raise ValueError(f"Acquisition source changed since preparation: {file}")
    write_json(
        root / "provenance/packages.json",
        dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
    )
    write_json(
        path,
        {
            "captured_utc": datetime.now(UTC).isoformat(),
            "model": study.plan["model"],
            "revision": study.plan["revision"],
            "seeds": study.plan["seeds"],
            "environment": environment(),
            "sha256": inventory(root),
        },
    )
    print(f"Recorded {path}. Keep the entire run directory with this file.")


def verify(root):
    expected = json.loads((root / "record.json").read_text())["sha256"]
    current = inventory(root)
    if expected != current:
        changed = sorted(
            k
            for k in expected.keys() | current.keys()
            if expected.get(k) != current.get(k)
        )
        raise ValueError(f"Record mismatch: {changed[:5]}")


def replay(study, *, figure_root=Path("figures/replay")):
    """Recreate tables and figures from saved predictions and residuals only."""
    if not study.pilot:
        raise ValueError("Replay expects a development-only pilot")
    verify(study.root)
    output = study.root / "replay"
    figures = figure_root / study.root.name
    stages = ["baseline", "dev"]
    if (study.root / "reversal").is_dir():
        stages.append("reversal")
    for stage in stages:
        originals = study.root / "analysis" / stage
        if stage == "reversal":
            analyze_reversal(study, output / stage)
        else:
            analyze(
                study, "dev", figures, baseline=stage == "baseline", output_root=output
            )
        for path in sorted(originals.glob("*.csv")):
            # Tolerate floating-point variation across BLAS backends, never reorder rows.
            pd.testing.assert_frame_equal(
                pd.read_csv(path),
                pd.read_csv(output / stage / path.name),
                atol=1e-7,
                rtol=1e-6,
                obj=path.name,
            )
    print("Verified raw files and reproduced all recorded CSVs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "verify", "replay"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.run)
        print(f"Verified {args.run}")
    else:
        (capture if args.action == "capture" else replay)(Study(args.run))


if __name__ == "__main__":
    main()
