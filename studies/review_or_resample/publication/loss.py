"""Post-outcome decision-loss check for the four pre-existing unaided readers.

The executable uses the two-study aggregate release by default. --derive is a
local-only check on the original scored source file. It never resolves a key.
"""

import argparse
from itertools import permutations
import json

from .evidence import FIVE, X, digest, ci_equal, load, load_file

SINGLES = {
    "llama": "fresh_llama",
    "gemma": "fresh_gemma",
    "mistral": "fresh_mistral",
    "phi": "one_expert",
}
WRITERS = ("qwen", "olmo", "equal_writers")
CHANNELS = ("all20", "recovered")
ENDS = ("avoided_errors", "added_correct")
SEED, DRAWS = 730109, 10_000
PERMS = tuple(permutations(range(6), 3))
OUT = X / "results/loss.json"


def mass(row, channel):
    """Integer reductions on cost-of-deferral endpoints, in 120ths per input."""
    suffix = "_recovered" if channel == "recovered" else ""
    grid = row["recovered" if suffix else "reads"]
    alone = [*row["blind" + suffix], row["solo" + suffix]]
    a, y = row["drafts"], row["label"]
    split = good = bad = 0
    # The policy difference is zero at an invalid or unanimous start.
    for i, j, k in PERMS:
        if a[i] is None or a[j] is None or a[k] is None or a[i] == a[j] == a[k]:
            continue
        split += 1
        votes = grid[0][i], grid[1][j], grid[2][k]
        if None in votes:
            continue
        if votes.count(y) >= 2:
            good += 1
        else:
            bad += 1
    return [
        (bad - split * (decision == 1 - y), split * (decision == y) - good) for decision in alone
    ]


def names():
    for w in WRITERS:
        for channel in CHANNELS:
            for reader in SINGLES:
                for end in ENDS:
                    yield f"{w}/{channel}/{reader}/{end}"


def endpoint(e, key):
    """Reconstruct benefit, including reversed quantiles for correct yield."""
    w, channel, reader, end = key.split("/")
    diff = e.panel(writer=w, bank=channel)["review_minus"][SINGLES[reader]]
    if end == "added_correct":
        point, lo, hi = diff["correct"]
        return [-point, -hi, -lo]
    if end != "avoided_errors":
        raise ValueError("Unknown loss")
    return diff["wrong"]


def summarize(draws):
    import numpy as np

    names_list = list(names())
    if draws.shape[1] != len(names_list) or not np.isfinite(draws).all():
        raise ValueError("Incomplete family")
    point, replicates = draws[0], draws[1:]
    adjusted = np.max(np.abs(replicates - point), axis=1)
    q = float(np.quantile(adjusted, 0.95, method="linear"))
    quarters = [float(np.quantile(p, 0.95)) for p in np.split(adjusted, 4)]
    bounds = np.quantile(replicates, [0.025, 0.975], axis=0)
    estimates = {}
    for j, key in enumerate(names_list):
        v = float(point[j])
        estimates[key] = {
            "pointwise": [v, *bounds[:, j].tolist()],
            "joint": [v, v - q, v + q],
        }
    return dict(
        seed=SEED,
        draws=len(replicates),
        family=len(names_list),
        common_width_pp=q,
        quarter_widths_pp=quarters,
        curves=estimates,
    )


def compute(rows):
    """Independently reconstruct paired source averages in the original draw order."""
    import numpy as np

    data = {k: {} for k in (*FIVE, "stints")}
    for row in rows:
        src = data[row["corpus"]].setdefault(row["group"], {})
        if row["corpus"] == "stints":
            continue  # consume the corresponding random draws, never mix this task in
        if row["writer"] in src:
            raise ValueError("Repeated group and writer")
        src[row["writer"]] = row
    rng = np.random.default_rng(SEED)
    avg = np.zeros((DRAWS + 1, 2, 16))
    for task, entries in sorted(data.items()):
        n = len(entries)
        if task != "stints":
            cells = []
            for _, group in sorted(entries.items()):
                a, b = group["qwen"], group["olmo"]
                if (a["label"], a["id"]) != (b["label"], b["id"]):
                    raise ValueError("Mismatched writers")
                cells.append([[mass(row, channel) for channel in CHANNELS] for row in (a, b)])
            base = np.asarray(cells, dtype=float).reshape(n, 32)
            scale = 100 / (len(PERMS) * len(FIVE) * n)
            avg[0] += base.sum(axis=0).reshape(2, 16) * scale
        for i in range(1, DRAWS + 1, 250):
            freq = rng.multinomial(n, np.full(n, 1 / n), size=250)
            if task != "stints":
                avg[i : i + 250] += (freq @ base).reshape(250, 2, 16) * scale
    both = avg.mean(axis=1, keepdims=True)
    return summarize(np.concatenate([avg, both], axis=1).reshape(DRAWS + 1, 48))


def validate(e, report):
    if (
        (report["draws"], report["seed"], report["family"]) != (DRAWS, SEED, 48)
        or report["common_width_pp"] < 0
        or set(report["curves"]) != set(names())
        or report["panel"] != digest(X / "results/panel.json.xz")
    ):
        raise ValueError("Invalid sensitivity family")
    radius = report["common_width_pp"]
    for key, estimates in report["curves"].items():
        target = endpoint(e, key)
        ci_equal(estimates["pointwise"], target, "Original percentile reproduction")
        m = target[0]
        ci_equal(estimates["joint"], [m, m - radius, m + radius], "Centered band")
    return report


def derive(e):
    private = X.parents[1] / "artifacts/reviewer/expansion/private/joined"
    recorded = load_file(X / "results/manifest.json")["join"]
    source = private / "decisions.jsonl"
    if (
        recorded != load_file(private / "release.json")
        or digest(source) != recorded["files"]["decisions"]
    ):
        raise ValueError("Original scored release required")
    with source.open() as f:
        out = compute(json.loads(s) for s in f)
    out["panel"] = digest(X / "results/panel.json.xz")
    validate(e, out)
    with OUT.open("x") as f:
        print(json.dumps(out, allow_nan=False, indent=2, sort_keys=True), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derive", action="store_true", help="Use the local scored bank")
    args = parser.parse_args()
    evidence = load()
    if args.derive:
        derive(evidence)
    report = validate(evidence, load_file(OUT))
    print("Reproduced 48 pointwise intervals and checked joint-band arithmetic")
    print("Common radius in percentage points", report["common_width_pp"])
    print("Quarter radii", report["quarter_widths_pp"])
