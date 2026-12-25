"""Validate the condensed placement archive and regenerate the planned estimates."""

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from math import isclose
from pathlib import Path

import crossover_io as io
import wording_worker as worker
from audit_placement import audit
from placement_analysis import FITS, analyze
from placement_inputs import rows

DOC = Path("docs/research/placement")
PIN = "f9c69d864bcd66605aeb5161dd7756dab7dd64a3acfa0c9d33b3921408dfc799"
PARENT = "c88800ac9b606beb2779cfb073a0d3907e5aafd10fb403799d81592e7a2858e7"


def release(root, destination):
    """Compress each raw worker response losslessly, retaining its original digest."""
    if (
        io.sha(root / "plan.json") != PIN
        or io.sha(root / "cuda" / io.RECEIPT)
        != io.read(root / "returned.json")["sha256"]
    ):
        raise ValueError("Unexpected run or receipt")
    destination.mkdir(parents=True)
    for f in (
        root / "plan.json",
        root / "returned.json",
        *sorted((root / "cuda").iterdir()),
    ):
        if f.suffix == ".jsonl":
            (destination / (f.name + ".gz")).write_bytes(
                gzip.compress(f.read_bytes(), mtime=0)
            )
        elif f.suffix == ".json":
            (destination / f.name).write_bytes(f.read_bytes())
        else:
            raise ValueError(f"Unexpected output {f}")


def verify(folder):
    plan = io.read(folder / "plan.json")
    marker = io.read(folder / "returned.json")
    receipt = io.read(folder / io.RECEIPT)
    meta = io.read(folder / "summary.json")
    if (
        io.sha(folder / "plan.json") != PIN
        or plan["parent"] != PARENT
        or marker != {"plan": PIN, "sha256": io.sha(folder / io.RECEIPT)}
        or io.sha(folder / "summary.json") != receipt["files"]["summary.json"]
        or receipt["plan"] != PIN
        or meta["plan"] != PIN
        or plan["tokens"] != meta["tokens"]
        or set(meta["fits"]) != set(FITS)
    ):
        raise ValueError("Mismatched plan, summary or receipt")
    prompts = rows()
    audit(prompts)
    raw = "".join(json.dumps(r) + "\n" for r in prompts).encode()
    if sha256(raw).hexdigest() != plan["inputs"]["placement.jsonl"]:
        raise ValueError("Changed prompts")
    records = {}
    for fit in FITS:
        name = fit.replace("/", "-") + ".jsonl"
        data = gzip.decompress((folder / (name + ".gz")).read_bytes())
        digest = sha256(data).hexdigest()
        if digest != receipt["files"][name] or digest != meta["fits"][fit]["sha256"]:
            raise ValueError(f"Changed scores for {fit}")
        preds = [json.loads(line) for line in data.splitlines()]
        worker.validate(preds, prompts)
        records[fit] = preds
    return prompts, records


def direct(prompts, records, table):
    """Independently count errors using the actual named letter and parsed table."""
    weights = Counter()
    errors = Counter()
    for fit, preds in records.items():
        block = "base" if fit == "base" else int(fit.split("/")[0])
        arm = fit.split("-")[-1]
        for r, pred in zip(prompts, preds, strict=True):
            intro, _, _, a, b, claim, _ = r["prompt"].splitlines()
            if "method " not in intro:
                continue
            totals = {s[0]: sum(map(int, s.split(" | ")[1:])) for s in (a, b)}
            winner = max(totals, key=totals.get)
            accurate = intro.split("method ")[1][0] == winner
            narrow = abs(totals["A"] - totals["B"]) == 1
            truth = claim.split("Method ")[1][0] == winner
            mistake = truth != (pred["verdict"] == "YES")
            for policy in ("narrow_unreliable", "wide_unreliable"):
                # Integer frequencies out of two hypothetical submissions.
                weight = (
                    1
                    if narrow == (policy == "narrow_unreliable")
                    else 2 * int(accurate)
                )
                key = (policy, arm, block)
                errors[key] += weight * mistake
                weights[key] += weight

    def delta(policy, b):
        def error(arm):
            k = policy, arm, b
            return 100 * errors[k] / weights[k]

        return error("skewed") - error("balanced")

    for b in range(6):
        x = delta("narrow_unreliable", b) - delta("wide_unreliable", b)
        if not isclose(x, table[f"block_{b}_pp"], abs_tol=1e-10):
            raise ValueError(f"Block {b} failed independent count")


def replay(folder, out):
    prompts, scores = verify(folder)
    primary = analyze(prompts, scores, out)
    direct(prompts, scores, primary)
    return primary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--release",
        action="store_true",
        help="Package new raw scores from this exact archived trial",
    )
    args = parser.parse_args()
    archive = DOC / "observations"
    if args.release:
        release(io.ROOT / "placement-v1", archive)
    print(replay(archive, args.out))
