"""Verify arm totals, matched quotas and empirical precision from public summaries.

Run with plain Python from the repository root. This program has no access to
private decisions and does not use the scoring, bootstrap or plotting modules.
"""

from __future__ import annotations

import argparse
import json
import math
from statistics import mean

from .evidence import FIVE, NEW, X, ci_equal, close, load

EXPECTED = dict(tabfact=2000, boolq=2000, semtab=420, scitail=1227, ruletaker=2000)


def integers(e, task, writer, n):
    cell = e.panel(task, writer)
    scaled = {k: cell["policies"][k]["correct"][0] * (120 * n) / 100 for k in ("review", "sample6")}
    total = {k: round(v) for k, v in scaled.items()}
    for k in scaled:
        if abs(scaled[k] - total[k]) > 1e-6 or not 0 <= total[k] <= 120 * n:
            raise ValueError("Arm totals must be nonnegative integers in units of 1/120")
    diff = (total["review"] - total["sample6"]) / (120 * n)
    close(100 * diff, e.x1(task, writer)[0], "Paired starts")
    return dict(correct_in_120ths=total, difference_pp=100 * diff)


def totals(e, task, n):
    r = e.route(task)
    valid = r["valid"]
    if r["inputs"] != n or not 0 < valid <= n:
        raise ValueError("Wrong transfer population")
    out = {"inputs": n, "valid": valid}
    for rule in ("risk", "value"):
        s = r["curves"][rule]["10"]
        reviewed = n * s["reviewed"]
        close(reviewed, valid / 10, "Equal expected reviews")
        flows = {k: n * s[k] for k in ("corrected", "spoiled", "lost")}
        gain = flows["corrected"] - flows["spoiled"] - flows["lost"]
        close(gain, n * (s["correct"] - r["never"]["correct"]), "Total incremental correct")
        close(100 * gain / n, r["gain_pp"]["10"][rule][0], "Absolute returns")
        out[rule] = dict(review_mass=reviewed, transitions=flows, net=gain)
    diff = (out["value"]["net"] - out["risk"]["net"]) / n
    close(100 * diff, e.v1(task)[0], "Quota-weighted comparison")
    out["difference_pp"] = 100 * diff
    return out


def verify(e, expected=EXPECTED):
    tasks = {}
    alternative = e.raw["audit_independent_stream"]
    variances = []
    for c in FIVE:
        n = e.panel(c)["counts"]["sources"]
        if n != expected[c]:
            raise ValueError("Unexpected group count for " + c)
        arms = {w: integers(e, c, w, n) for w in ("qwen", "olmo")}
        d = mean(a["difference_pp"] for a in arms.values())
        second = e.panel(c)["counts"]["contrasts"]["sample6"]["source_second_moment"]
        var = (second * 10000 - d * d) / n
        if var < -1e-10:
            raise ValueError("Negative empirical variance")
        variances.append(max(var, 0))
        close(d, e.x1(c)[0], "Within-source writer weights")
        tasks[c] = dict(arms=arms, sources=n, paired_second_moment=second, difference_pp=d)
    x = mean(t["difference_pp"] for t in tasks.values())
    close(x, e.x1()[0], "Macro X1")
    se = math.sqrt(sum(variances)) / 5
    exact = alternative["five_task"]["exact_bootstrap_se_pp"]["review_minus_sample6_pp"]
    close(se, exact["equal_writers"], "Exact empirical bootstrap SE")
    vtasks = {c: totals(e, c, expected[c]) for c in NEW}
    v = mean(t["difference_pp"] for t in vtasks.values())
    close(v, e.v1()[0], "Macro V1")
    ci_equal(e.x1(), e.raw["audit_panel"]["five_task_review_minus_sample6_pp"], "Separate X1")
    ci_equal(e.v1(), e.raw["audit_routing"]["primary_pp"], "Separate V1")
    return dict(
        X1=dict(tasks=tasks, point_pp=x, empirical_bootstrap_se_pp=se),
        V1=dict(tasks=vtasks, point_pp=v),
        registered_pp=dict(X1=e.x1(), V1=e.v1()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Create a new receipt once")
    record = parser.parse_args().record
    result = verify(load())
    audit = X / "results/primary_totals.json"
    data = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if record:
        with audit.open("x", encoding="utf-8") as stream:
            stream.write(data)
    if not audit.is_file():
        raise FileNotFoundError("Missing published cross-check")
    if audit.read_text() != data:
        if json.loads(audit.read_text()) != result:
            raise ValueError("Receipt differs from public inputs")
    print("Recomputed signed points, justified quotas and X1 standard error")
    print(result["registered_pp"])


if __name__ == "__main__":
    main()
