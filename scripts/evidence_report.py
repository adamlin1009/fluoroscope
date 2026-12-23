"""Validate paired evidence estimates and summarize the repeated display."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from audit_evidence import audit
from evidence_analysis import CASES, FITS, analyze
from plot_evidence import plot
from wording_report import _csv, performance

REPEAT = {f"evidence-v1-{i:04d}" for i in (35, 46, 93)}


def _read(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def _diagnostics(pairs):
    counts = defaultdict(Counter)
    for row in pairs:
        count = counts[row["fit"]]
        count["pairs"] += 1
        count["rank_ties"] += int(row["rank_tie"])
        for truth in ("false", "true"):
            count["verdict_ties"] += int(row[truth + "_tie"])
            count["other_tokens"] += int(row[truth + "_token"]) not in (14004, 8996)
    for fit in FITS:
        yield {"fit": fit, **counts[fit]}


def _sensitivity(pairs, effects):
    # Each training type contributes half a block. At this stage a row
    # represents both versions of the same table under a single cue.
    contribution = defaultdict(float)
    for row in pairs:
        if row["fit"] == "base":
            continue
        block, fit = row["fit"].split("/")
        sign = 1 if fit.endswith("-skewed") else -1
        weight = -1 if row["cue"] == "neutral" else 0.25
        a, b = float(row["true_nats"]), float(row["false_nats"])
        credit = 100 if a > b else 50 if a == b else 0
        contribution[block, row["case"]] += sign * weight * credit / 2

    primary = {
        r["block"]: float(r["mean"])
        for r in effects
        if (r["metric"], r["train"], r["arm"], r["cue"])
        == ("rank", "mean", "change", "named_minus_neutral")
    }
    blocks = [str(i) for i in range(6)]
    for block in [*blocks, "mean"]:
        selected = blocks if block == "mean" else [block]
        scores = {c: fmean(contribution[b, c] for b in selected) for c in CASES}
        original = fmean(scores.values())
        if not math.isclose(primary[block], original, abs_tol=1e-10):
            raise ValueError("Primary rank change disagrees with paired records")
        displays = [v for c, v in scores.items() if c not in REPEAT]
        displays.append(fmean(scores[c] for c in sorted(REPEAT)))
        yield {
            "block": block,
            "datasets": len(scores),
            "displays": len(displays),
            "by_dataset_pp": original,
            "by_display_pp": fmean(displays),
        }


def _supplement(source, dest):
    pairs = list(_read(source / "pairs.csv"))
    _csv(dest / "counts.csv", list(_diagnostics(pairs)))
    _csv(
        dest / "sensitivity.csv",
        list(_sensitivity(pairs, _read(source / "effects.csv"))),
    )


def report(data, checks, info, parent, out: Path):
    """Export only after independent raw and paired replays have agreed."""
    if len(data) != 26250 or checks or out.exists() or set(info["fits"]) != set(FITS):
        raise ValueError("Expected all judgments, 25 fits and a new output directory")
    import wording

    _, plan, _, _ = wording.checked(wording.io.ROOT / "evidence-v1", info["plan"])
    for module in ("evidence_analysis", "audit_evidence", "crossover_analysis"):
        src = f"scripts/{module}.py"
        if wording.io.sha(Path(src)) != plan["sources"][src]:
            raise ValueError(f"Analysis source changed since preparation: {src}")
    for fit in info["fits"].values():
        stats = fit["stats"]
        if set(stats) != {"evidence"} or stats["evidence"]["examples"] != 1050:
            raise ValueError("Expected only the evidence panel in every fit")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "results"
        analyze(data, stage)
        audit(data, stage)
        displays = defaultdict(set)
        for row in data:
            lines = row["prompt"].splitlines()[3:5]
            displays[tuple(sorted(line[4:] for line in lines))].add(row["case"])
        if len(displays) != 103 or [v for v in displays.values() if len(v) > 1] != [
            REPEAT
        ]:
            raise ValueError("Repeated display does not match the sensitivity plan")
        _supplement(stage, stage)
        _csv(stage / "performance.csv", list(performance(info["fits"])))
        plot(stage / "effects.csv", stage)
        stage.rename(out)
    print("Verified evidence swaps, paired effects and repeated-display weighting.")


def replay(source):
    audit(None, source)
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        _supplement(source, dest)
        for file in dest.iterdir():
            if file.read_bytes() != (source / file.name).read_bytes():
                raise ValueError(f"Recomputed {file.name} differs")
    print("Verified paired effects, counts and repeated-display sensitivity.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    replay(cli.parse_args().source)
