"""Check identity orders, replay all paired contrasts and export the order study."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import crossover_io as io
import wording
from audit_order import audit
from order_analysis import analyze
from order_stability import export
from plot_order import plot
from wording_report import _csv, performance


def repeats(data, parent, *, expected=412):
    """Pair by the original request ID, never by the current batch index."""
    panel = defaultdict(dict)
    for row in data:
        if row["order"] == "123":
            key = row["parent_id"]
            identity = panel[row["fit"]]
            if key in identity:
                raise ValueError("Repeated identity-order row")
            identity[key] = row
    base = io.ROOT / "wording-v1"
    if base.exists():
        pin = io.sha(base / "plan.json")
        _, plan, _, groups = wording.checked(base, pin)
        previous, _, _ = wording.verified(base, plan, pin, groups)
        reference = {r["request_id"]: r for r in previous if r["fit"] == "base"}
    else:
        reference = None
    plan = io.read(parent / "plan.json")
    pin = io.sha(parent / "plan.json")
    for job in [None, *io.jobs(plan)]:
        if job is None:
            if reference is None:
                continue
            fit = "base"
            old = reference
        else:
            fit = job[0]
            source = parent / "cuda" / fit
            io.verify(source, plan, pin, job, "cuda")
            old = {
                r["request_id"]: r for r in wording.rows(source / "predictions.jsonl")
            }
        if len(panel[fit]) != expected:
            raise ValueError("Missing original order")
        diffs = []
        flips = 0
        for key, row in panel[fit].items():
            earlier = old[key]
            flips += row["verdict"] != earlier["verdict"]
            a, b = [r["logp_yes"] - r["logp_no"] for r in (earlier, row)]
            diffs.append(abs(a - b))
        yield {
            "fit": fit,
            "decisions": len(diffs),
            "changed_margins": sum(x > 0 for x in diffs),
            "changed_verdicts": flips,
            "max_absolute_nats": max(diffs),
        }


def report(data, checks, info, parent, out: Path):
    if checks or out.exists():
        raise ValueError("Expected only table judgments and a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "results"
        analyze(data, stage)
        audit(data, stage)
        _csv(stage / "repeats.csv", list(repeats(data, parent)))
        _csv(stage / "performance.csv", list(performance(info["fits"])))
        export(data, stage / "stability.csv")
        plot(stage / "effects.csv", stage)
        stage.rename(out)
    print("Verified order estimates and original-order repeats.")
