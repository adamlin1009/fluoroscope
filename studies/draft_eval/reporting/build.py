"""Recreate the report from the public aggregates, without contacting a service."""

import json
from pathlib import Path
from datetime import datetime
import os
import tempfile

from public_check import HERE, read, sha, check_all, verified_files, ensure
from printkit import canvas, page, finish, save_art
from exhibit import exhibit
from tables import emit
from algebra import fill_check, control
from numerical import diagnostic

import graphics as g
import methods as m
import metrics as q


def evidence():
    data = verified_files()
    summary = read(HERE / "results/summary.json")
    checks = read(HERE / "predictions/checks.json")
    usage = read(HERE / "results/usage.json")
    ensure(
        usage["verified_predictions"] == sha(HERE / "predictions/joint.json"), "Unrelated ledger"
    )
    reports = checks["charges"]
    syntax = read(HERE / "results/mistral.json")
    ensure(syntax["source_check"] == sha(HERE / "predictions/checks.json"), "Unrelated diagnostic")
    formats = read(HERE / "predictions/format-audit.json")["counts"]
    for condition, numbers in syntax["counts"].items():
        records = [v for k, v in formats.items() if k.endswith("/mistral/" + condition)]
        for field, source in [
            ("requests", "requests"),
            ("layout", "layout"),
            ("retries", "retries"),
            ("rejected", "invalid"),
        ]:
            ensure(numbers[field] == sum(x[source] for x in records), "Mistral count")
        ensure(
            sum(syntax["retry_syntax_among_rejections"][condition].values()) == numbers["rejected"],
            "Missing rejection",
        )
        ensure(
            numbers["valid_first"] + numbers["layout"] + numbers["retries"] == numbers["requests"]
            and numbers["valid_retry"] + numbers["rejected"] == numbers["retries"],
            "Response paths",
        )

    def count(key):
        return sum(row["total"][key] for row in reports.values())

    reads = sum(w["repeat"]["attempts"] for w in reports.values())
    spent = usage["provider_by_phase"]["evaluation"]
    total = usage["provider_usd"]
    actual = count("attempts") + reads
    n = sum(v["n"] for v in data.values())
    launches = [r for r in usage["schedule"] if r["phase"] == "evaluation" and r["kind"] == "L40S"]
    began = min(datetime.fromisoformat(r["started"]).timestamp() for r in launches)
    transport = read(HERE / "predictions/transport.json")
    ensure(transport["checks"] == sha(HERE / "predictions/checks.json"), "Transfer ledger")
    ensure(set(transport["roles"]) == set(reports), "Incomplete transport")
    for role, receipt in transport["roles"].items():
        (entry,) = reports[role]["history"]
        ensure(entry["response"] == receipt["response"] and entry["complete"], "Worker response")
        ensure(
            entry["worker_s"] == receipt["worker_s"]
            and reports[role]["blocks"] == receipt["blocks"],
            "Worker totals",
        )
    end = max(
        datetime.fromisoformat(r["finished"]).timestamp() for r in transport["roles"].values()
    )
    worker = sum(z["measured_worker_s"] for z in reports.values())
    aggregate = (
        f"Of {22 * n:,} scheduled requests, {22 * n - count('requests')} depended on invalid drafts and could not be constructed. "
        f"We executed {count('requests'):,} requests, {count('retries'):,} model retries and {reads:,} repeat attempts, "
        f"or {actual:,} inference attempts. Excluding repeats, the requests used {count('input'):,} logical input and "
        f"{count('generated'):,} generated tokens. vLLM reported {count('cached'):,} cached input tokens. "
        f"The four workers took {worker / 3600:.3f} GPU-hours combined. From first GPU reservation to last worker finish, "
        f"collection took {(end - began) / 60:.1f} minutes with three readers in parallel after the writer."
    )
    capacities = usage["provider_resources"]
    bytes_ = sum(x["bytes"] for x in usage["volumes"].values())
    money = (
        f"Modal attributed USD {total:.3f} to the study by {usage['as_of'][11:16]} UTC. Of that, USD {spent:.3f} "
        f"covered evaluation, about USD {spent / n:.5f} per acquired group. The full study used USD "
        f"{capacities.get('L40S', 0):.3f} in GPU time, {capacities.get('CPU', 0):.3f} in CPU, "
        f"{capacities.get('Memory', 0):.3f} in memory and {capacities.get('Network Egress', 0):.3f} in egress. "
        f"The separate conservative ledger counted USD {usage['reservations_usd']:.2f} against the USD 25 limit, "
        f"including two full reservations after errors and USD {usage['separate_allowance']:.2f} of allowances. "
        f"The volumes held {bytes_ / 2**30:.1f} GiB. These figures are usage snapshots before credits, subject to billing lag."
    )
    data.update(
        summary=summary,
        checks=checks,
        usage=usage,
        syntax=syntax,
        acquisition_text=aggregate,
        spend_text=money,
        aggregate=dict(
            total_inputs=n,
            nominal=22 * n,
            dispatched=count("requests"),
            retries=count("retries"),
            repeats=reads,
            attempts=actual,
            worker_s=worker,
            acquisition_wall_s=end - began,
            usage_per_group_usd=spent / n,
        ),
    )
    return data


def render(p, data):
    import findings as f
    import detail as s

    sections = [
        ("Principal findings", f.overview),
        ("Assignment and identification", m.design),
        ("Models and sources", m.sampling),
        ("Primary comparison", f.primary),
        ("Mechanism analysis", f.mechanism),
        ("Controlled advice", f.controlled),
        ("An exact decomposition", s.factors),
        ("Value of review", f.selective),
        ("Secondary comparisons", f.adaptive),
        ("Coverage and errors", s.coverage),
        ("Operational outcomes", q.workflows),
        ("Compute efficiency", q.work),
        ("Backend and throughput", q.backend),
        ("Response format audit", s.formatting),
        ("Prior work", m.literature),
        ("Research decision", f.decision),
        ("Inference and robustness", m.estimation),
        ("Matched comparisons", s.matched),
        ("Unanimous approval", s.approval),
        ("Numerical sensitivity", s.resampling),
        ("Reproduction and cost", q.reproduce),
        ("References", m.references),
    ]
    for i, (title, fn) in enumerate(sections, 1):
        page(p, i, title)
        h = fn(p, data)
        print(f"{i:2d}  {title:34s}  {h:.0f} pt")
        finish(p, h)


def build(dst):
    out = dst / "figures"
    out.mkdir(exist_ok=True, parents=True)
    checked = check_all()
    data = evidence()
    core = {k: data[k] for k in ("tabfact", "boolq")}
    (dst / "recount.json").write_text(
        json.dumps(checked, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    (dst / "acquisition.json").write_text(
        json.dumps(data["aggregate"], indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    data["independent"] = fill_check(core)
    data["post"] = dict(advice_identity=control(core), monte_carlo=diagnostic())
    (dst / "diagnostics.json").write_text(json.dumps(data["post"], indent=2, sort_keys=True) + "\n")
    # Stable study timestamp for the PDF metadata across machines.
    os.environ["SOURCE_DATE_EPOCH"] = str(
        int(datetime.fromisoformat(data["usage"]["as_of"]).timestamp())
    )
    emit(dst / "tables", core)
    exhibit(dst / "explorer.html", core)
    raw, p = canvas("When three reviewers read the same draft")
    render(p, data)
    p.c.save()
    (dst / "study.pdf").write_bytes(raw.getvalue())
    for name, fn, label, h in [
        ("assignment", g.assignment, "How the nine votes are grouped", 210),
        ("contrasts", g.effects, "Assignment and adaptive review", 260),
        ("responsiveness", g.movement, "Reader responsiveness on natural drafts", 195),
        ("advice", g.stress, "Shared and independent advice errors", 226),
        ("corrections", g.corrections, "Rescues, spoiled answers and lost coverage", 246),
        ("frontier", g.efficiency, "Accuracy versus compute", 252),
    ]:
        save_art(out / name, fn, label, core, h)
    files = {str(p.relative_to(dst)): sha(p) for p in sorted(dst.rglob("*")) if p.is_file()}
    (dst / "checksums.json").write_text(json.dumps(files, indent=2, sort_keys=True) + "\n")


def publish():
    """Write new files only after every plot and verification step has succeeded."""
    root = Path(os.getenv("FLUOROSCOPE_REPORT", str(HERE / "report")))
    root.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        here = Path(tmp)
        build(here)
        for p in sorted(here.rglob("*")):
            if p.is_file():
                dest = root / p.relative_to(here)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists() or sha(p) != sha(dest):
                    p.replace(dest)


if __name__ == "__main__":
    publish()
