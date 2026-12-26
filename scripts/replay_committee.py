"""Reproduce the controlled majority comparison from HELM-derived vote codes."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import committee_math as calc
import numpy as np
import override_audit as audit
from committee_source import DOC, LIMIT, MIN_VALID, TASKS, digest, read, sources, write

VOTES = DOC / "votes"
PIN = "9486b2160e51af4004212a035aaeeec2868f9fde308b42dbf0a5e30aa1f35832"


def verify(root):
    sources()
    h = sha256()
    for p in sorted(root.glob("*.csv")):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    if h.hexdigest() != PIN:
        raise ValueError("Different vote or provenance files")


def eligible(root, task, trials):
    roster = read(root / f"{task}_runs.csv")
    questions = read(root / f"{task}_items.csv")
    runs = read(root / f"{task}_votes.csv")
    if (
        len(roster) != 65
        or len(questions) != LIMIT
        or len({q["input_sha256"] for q in questions}) != LIMIT
    ):
        raise ValueError("Invalid source coverage")
    identity = digest("\n".join(",".join(q.values()) for q in questions))
    if any(r["panel"] != identity for r in runs):
        raise ValueError("Panel ID differs from item file")
    signature = Counter(r["panel"] for r in roster if r["panel"])
    if identity != min(signature, key=lambda k: (-signature[k], k)):
        raise ValueError("Wrong study panel")
    bykey = {(r["key"], int(r["trial"])): r for r in runs}
    if len(bykey) != len(runs):
        raise ValueError("Duplicate model trial")
    selected = []
    for r in roster:
        if r["panel"] != identity:
            continue
        key = r["key"]
        data = [bykey[key, t] for t in range(int(bykey[key, 0]["trials"]))]
        for row in data:
            v = row["votes"]
            if (
                len(v) != LIMIT
                or set(v) - set("01?")
                or LIMIT - v.count("?") != int(row["parsed"])
                or row["model"] != data[0]["model"]
                or row["provider"] != data[0]["provider"]
            ):
                raise ValueError("Invalid votes or metadata")
        if (int(data[0]["parsed"]) >= MIN_VALID) != (r["status"] == "included"):
            raise ValueError("Eligibility discrepancy")
        if len(data) >= trials and all(
            int(k["parsed"]) >= MIN_VALID for k in data[:trials]
        ):
            selected.append(key)
    common = np.ones(LIMIT, dtype=bool)
    for key in selected:
        for j in range(trials):
            common &= np.fromiter((v != "?" for v in bykey[key, j]["votes"]), bool)
    questions = [q for q, ok in zip(questions, common, strict=True) if ok]
    y = np.array([int(q["truth"]) for q in questions])
    tags = tuple(bykey[k, 0]["provider"] for k in selected)
    if len(selected) < 6 or len(set(tags)) < 3 or len(y) < 500 or set(y) != {0, 1}:
        raise ValueError(f"Coverage gate failed in {task}, {trials} trials")
    panels = []
    for j in range(trials):
        models = [bykey[k, j] for k in selected]
        x = np.array(
            [
                [int(v) for v, keep in zip(m["votes"], common, strict=True) if keep]
                for m in models
            ]
        ).T
        panels.append(
            calc.Panel(
                task,
                tuple(m["model"] for m in models),
                tags,
                tuple(t["cluster_sha256"] for t in questions),
                x,
                y,
            )
        )
    return panels


def recount(panel, results):
    """Check vote formulas without the matrix of latent response types."""
    y = panel.truth
    win = panel.votes == y[:, None]
    n, m = win.shape
    correct = win.sum(axis=1)
    wrong = m - correct
    denom = m * (m - 1) * (m - 2)
    fixes = (wrong * correct * (correct - 1)).mean() / denom
    harms = (correct * wrong * (wrong - 1)).mean() / denom
    split = 3 * (correct * wrong).mean() / (m * (m - 1))
    perm_fixes = perm_harms = 0
    for j in range(m):
        rest = correct - win[:, j]
        miss = m - 1 - rest
        for c in (0, 1):
            cases = y == c
            s = win[cases, j].mean()
            perm_fixes += (1 - s) * (rest[cases] * (rest[cases] - 1)).sum()
            perm_harms += s * (miss[cases] * (miss[cases] - 1)).sum()
    reported = [[r["corrected_pct"], r["lost_pct"]] for r in results]
    expected = 100 * np.array(
        [[fixes, harms], [perm_fixes / (n * denom), perm_harms / (n * denom)]]
    )
    if (
        not np.allclose(reported, expected, rtol=0, atol=1e-8)
        or not np.isclose(
            results[0]["override_pct"], 100 * split / 3, atol=1e-8, rtol=0
        )
        or not np.isclose(
            results[0]["opposite_override_pct"], 100 * (1 - split), atol=1e-8, rtol=0
        )
    ):
        raise ValueError("Literal split vote accounting failed")
    return {
        "task": panel.task,
        "questions": n,
        "models": m,
        "committees": denom // 2,
        "unanimous_pct": 100 * (1 - split),
        "observed_fixes_pct": expected[0, 0],
        "observed_losses_pct": expected[0, 1],
        "reassigned_fixes_pct": expected[1, 0],
        "reassigned_losses_pct": expected[1, 1],
    }


def analyze(root, task):
    (panel,) = eligible(root, task, 1)
    trial_panels = eligible(root, task, 3)
    estimates, models, counts = calc.evaluate(panel, by_model=True)
    summary = recount(panel, estimates)
    comparisons = calc.intervals(panel, estimates)
    trial0 = read(root / f"{task}_votes.csv")
    trial0 = [x for x in trial0 if x["model"] in panel.models and x["trial"] == "0"]
    summary.update(
        providers=len(set(panel.providers)),
        clusters=len(set(panel.clusters)),
        unparsed=sum(LIMIT - int(x["parsed"]) for x in trial0),
        missing=sum(int(x["missing"]) for x in trial0),
        truncated=sum(int(x["truncated"]) for x in trial0),
        unknown_truncation=sum(int(x["truncation_unknown"]) for x in trial0),
    )
    rows = []

    def append(label, panel, estimates):
        for r in estimates:
            rows.append(
                {
                    "task": task,
                    "analysis": label,
                    "questions": len(panel.truth),
                    "models": len(panel.models),
                    "providers": len(set(panel.providers)),
                    **r,
                }
            )

    append("primary", panel, estimates)
    append("different_providers", panel, calc.evaluate(panel, distinct=True)[0])
    for provider in sorted(set(panel.providers)):
        rest = panel.omit(provider)
        r = calc.evaluate(rest)[0]
        recount(rest, r)
        append("omit_" + provider, rest, r)
    for j, p in enumerate(trial_panels):
        r = calc.evaluate(p)[0]
        recount(p, r)
        append("trial_" + str(j), p, r)
    logs = []
    for row, (p, x) in zip(estimates, counts, strict=True):
        q = x.sum()
        if q > 0.5:
            feasible = audit.bounds(p, q, 0)
            if (feasible is None) == bool(row["compatible"]):
                raise ValueError("Inversion and LP compatibility disagree")
            low, high = audit.bounds(p, q, 1)
            if not low[0] - 1e-8 <= row["gain_pp"] <= high[0] + 1e-8:
                raise ValueError("Gain outside marginal bounds")
        logs.append(
            {
                "task": task,
                "condition": row["condition"],
                "q": q,
                **dict(zip(audit.CELLS, p.ravel(), strict=True)),
            }
        )
    return summary, rows, [{"task": task, **r} for r in models], comparisons, logs


def replay(root, out):
    verify(root)
    outputs = [analyze(root, t) for t in TASKS]
    out.mkdir(parents=True)
    write(out / "coverage.csv", [r[0] for r in outputs])
    for i, label in enumerate(("effects", "advisers", "intervals", "observables"), 1):
        write(out / f"{label}.csv", (v for r in outputs for v in r[i]))
    for coverage, _, _, intervals, _ in outputs:
        diff = {
            v["metric"]: v
            for v in intervals
            if v["condition"] == "observed_minus_reassigned"
        }
        print(
            coverage["task"],
            "observed minus reassigned",
            {
                k: tuple(round(v[t], 3) for t in ("mean_pp", "lower", "upper"))
                for k, v in diff.items()
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    replay(VOTES, parser.parse_args().out)
