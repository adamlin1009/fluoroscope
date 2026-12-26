"""Build a reproducible source-only review ZIP from the repository root."""

import argparse
import hashlib
import json
import subprocess
import tomllib
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from check_review_outputs import commitments

MODULES = [
    "audit_numerics",
    "audit_graphics",
    "plot_calibration",
    "committee_source",
    "reward_source",
    "reward_math",
    "select_reward",
    "vote_audit",
    "dissent_source",
    "hh_evaluate",
    "hh_policy",
    "hh_source",
    "mono_cost",
    "mono_evaluate",
    "mono_fit",
    "mono_joint",
    "mono_limits",
    "mono_query",
    "mono_raw_check",
    "mono_rules",
    "mono_source",
    "mono_support",
    "mono_tournament",
    "mono_viewer",
    "info_evaluate",
    "info_fit",
    "info_joint",
    "info_math",
    "info_prior",
    "info_raw_check",
    "info_source",
    "info_theory",
    "check_audit_figures",
    "check_review_outputs",
    "verify_audit_tables",
    "plot_info",
    "plot_monotone",
]
INPUTS = {
    "reward": ("sources",),
    "audit-transfer": ("sources", "packet"),
    "dissent": ("sources", "packet"),
    "monotone": ("sources", "packet"),
    "local-information": ("sources", "packet", "original"),
}
PACKAGES = ("numpy", "pyarrow", "scipy", "matplotlib", "pillow", "pytest")


def versions(packages):
    result = {}
    pending = list(PACKAGES)
    while pending:
        name = pending.pop()
        if name in result:
            continue
        matches = [p for p in packages if p["name"] == name]
        if len(matches) != 1:
            raise ValueError("Check pins for " + name)
        result[name] = matches[0]["version"]
        pending.extend(d["name"] for d in matches[0].get("dependencies", []))
    return result


def environment():
    # Constrain even the transitive dependencies to their research versions.
    locked = versions(tomllib.loads(Path("uv.lock").read_text())["package"])
    constraints = [n + "==" + v for n, v in sorted(locked.items())]
    project = (
        '[project]\nname = "fluoroscope-review"\nversion = "0.1.0"\n'
        'requires-python = ">=3.12,<3.13"\ndependencies = '
        + json.dumps(PACKAGES)
        + "\n"
        "[tool.uv]\nconstraint-dependencies = " + json.dumps(constraints) + "\n"
    )
    with TemporaryDirectory() as temp:
        base = Path(temp)
        (base / "pyproject.toml").write_text(project)
        subprocess.run(
            ["uv", "lock", "--offline", "--no-config", "--python", "3.12"],
            cwd=base,
            check=True,
        )
        lock = (base / "uv.lock").read_bytes()
    for pkg in tomllib.loads(lock.decode())["package"]:
        if pkg["source"].get("virtual") == ".":
            continue
        if (
            pkg["source"] != {"registry": "https://pypi.org/simple"}
            or locked.get(pkg["name"]) != pkg["version"]
        ):
            raise ValueError("Unexpected package source")
    return {
        "uv.lock": lock,
        "pyproject.toml": project.encode(),
        ".python-version": b"3.12\n",
    }


def paths():
    files = [f"scripts/{m}.py" for m in MODULES]
    files += [
        "scripts/choose_info.sh",
        "scripts/choose_monotone.sh",
        "scripts/mono_explorer.html",
        "scripts/review_from_source.sh",
        "tests/test_monotone.py",
        "tests/test_local_information.py",
    ]
    for d, studies in INPUTS.items():
        files += [f"docs/research/{d}/{k}.csv" for k in studies]
    files += [
        "docs/research/monotone/plan.md",
        "docs/research/local-information/plan.md",
    ]
    return {f: f for f in files} | {
        "README.md": "docs/research/reviews/selection/package.md"
    }


def extend(content):
    from check_tie_outputs import PILOT, RESULTS
    from check_tie_outputs import commitments as tie_commitments

    files = (
        "scripts/judge_ties.py",
        "scripts/choose_judge_ties.sh",
        "scripts/review_ties_from_source.sh",
        "scripts/check_tie_outputs.py",
        "scripts/tie_evaluate.py",
        "scripts/tie_joint.py",
        "scripts/tie_bounds.py",
        "scripts/check_judge_ties.py",
        "scripts/plot_judge_ties.py",
        "tests/test_judge_ties.py",
    )
    content.update({k: Path(k).read_bytes() for k in files})
    plan = "docs/research/judge-ties/plan.md"
    original = Path(plan).read_text()
    if original.count("Roundtable `790c98492`") != 1:
        raise ValueError("Check review reference")
    content[plan] = original.replace("Roundtable `790c98492`", "Roundtable").encode()
    content["README.md"] = (
        Path("docs/research/reviews/selection/extended.md").read_bytes()
        + b"\n"
        + content["README.md"]
    )
    content["ties.json"] = (
        json.dumps(tie_commitments(PILOT + RESULTS), indent=2, sort_keys=True).encode()
        + b"\n"
    )


def build(out, include_ties=False):
    if out.exists() or out.suffix != ".zip":
        raise ValueError("Provide a new .zip filename")
    content = {k: Path(v).read_bytes() for k, v in paths().items()}
    content.update(environment())
    content["answers.json"] = (
        json.dumps(commitments(), indent=2, sort_keys=True).encode() + b"\n"
    )
    if include_ties:
        extend(content)
    content["SOURCE_ONLY.sha256"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(content.items())
    ).encode()
    out.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as f:
        for key, blob in sorted(content.items()):
            info = zipfile.ZipInfo("fluoroscope-review/" + key)
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            f.writestr(info, blob, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    print(
        hashlib.sha256(out.read_bytes()).hexdigest(),
        out,
        "files",
        len(content),
        "bytes",
        out.stat().st_size,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--include-ties", action="store_true")
    args = cli.parse_args()
    build(args.out, args.include_ties)
