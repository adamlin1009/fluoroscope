"""Reconcile aggregate tables with a separate raw-vote, scalar recount."""

import math
from .design import require

ARMS = {"later": "B+", "earlier": "B-", "blind_random": "blind_mix"}
METRICS = {"coverage": "U", "unsafe": "W", "defer": "deferred", "matched_unsafe": "matched_W"}
MOVES = {
    "moved": "moved",
    "old_missed": "old_missed",
    "old_moved": "old_moved",
    "abs_yes": "absolute",
    "oracle": "oracle_width",
    "cycle_abs_yes": "cycle_absolute",
}


def compare(results, ref):
    checked = 0
    error = 0.0
    undefined = 0

    def account(a, b, what):
        nonlocal checked, error, undefined
        checked += 1
        if b is None:
            require(a is None or a == "" or math.isnan(float(a)), "Should be undefined: " + what)
            undefined += 1
        else:
            d = abs(float(a) - b)
            require(d <= 2e-11, "Independent recount disagrees: " + what)
            error = max(error, d)

    def cell(r):
        return ref["cells" if r["format"] == "natural" else "recovered"][
            r["scope"] + "/" + r["writer"]
        ]

    for r in results["policies"]:
        value = cell(r)[r["stage"]]["arms"][ARMS.get(r["arm"], r["arm"])]
        name = METRICS.get(r["metric"], r["metric"])
        if name == "issued_accuracy":
            v = value["correct"] / value["issued"] if value["issued"] else None
        else:
            v = value[name]
        account(r["estimate"], v, f"{r['stage']} {r['arm']} {name}")
    for r in results["contrasts"]:
        section = cell(r)[r["stage"]]
        x, y = [ARMS.get(r[k], r[k]) for k in ("left", "right")]
        a, b = section["arms"][x], section["arms"][y]
        m = METRICS.get(r["metric"], r["metric"])
        if m == "matched_W":
            v = (
                None
                if None in (a["risk"], b["risk"])
                else min(a["U"], b["U"]) * (a["risk"] - b["risk"])
            )
        elif m == "issued_accuracy":
            v = (
                None
                if not (a["issued"] and b["issued"])
                else (a["correct"] / a["issued"] - b["correct"] / b["issued"])
            )
        else:
            v = None if None in (a[m], b[m]) else a[m] - b[m]
        account(r["estimate"], v, f"{r['stage']} {x}-{y} {m}")
    for r in results["movement"]:
        if r["metric"] in MOVES:
            account(r["estimate"], cell(r)["movement"][MOVES[r["metric"]]], r["metric"])
    for r in results["counts"]:
        s = cell(dict(scope=r["task"], writer=r["writer"], format=r["format"]))
        for k in ("invalid", "complete", "incomplete", "stop_correct", "stop_wrong"):
            account(r[k], s["counts"][k], k)
        for k in ("moved", "missed"):
            account(r[k], s["support"]["old_missed" if k == "missed" else k], k)
    return {
        "point_checks": checked,
        "undefined_matches": undefined,
        "maximum_difference_below": 2e-11,
        "observed_maximum_rounded_10_places": round(error, 10),
        "independent_bootstrap": ref["bootstrap"],
    }
