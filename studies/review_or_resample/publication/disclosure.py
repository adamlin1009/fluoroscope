"""Keep study estimates fixed. Limit disclosure when copying them to public storage."""

import copy
import math

MIN_BIN = 10


def coarsen(rows, minimum=MIN_BIN):
    """Pool sparse adjacent nonempty bins from the low end, folding back a short tail.

    Read only bin positions and counts when choosing the partition. Return the
    inclusive first and last occupied indices and count-weighted averages.
    """
    chunks = []
    bucket = []
    previous = -1
    for index, count, pred, outcome in rows:
        if (
            type(index) is not int
            or type(count) is not int
            or not previous < index <= 9
            or count < 1
            or not (math.isfinite(pred) and math.isfinite(outcome))
        ):
            raise ValueError("Malformed bin")
        previous = index
        bucket.append((index, count, pred, outcome))
        if sum(r[1] for r in bucket) >= minimum:
            chunks.append(bucket)
            bucket = []
    if bucket:
        if not chunks:
            return []
        chunks[-1].extend(bucket)
    output = []
    for group in chunks:
        n = sum(r[1] for r in group)
        pred, outcome = [math.fsum(r[1] * r[j] for r in group) / n for j in (2, 3)]
        output.append([group[0][0], group[-1][0], n, pred, outcome])
    return output


def restrict(reports):
    """Remove entire joint histograms and protect reliability cells before export."""
    out = dict(reports)
    out["swaps"] = dict(reports["swaps"])
    del out["swaps"]["histogram"]
    out["routing"] = copy.deepcopy(reports["routing"])
    counts = {"series": 0, "published_bins": 0, "min_count": MIN_BIN}
    for task in out["routing"]["by_task"].values():
        for row in (task["qwen"], task["olmo"]):
            for stats in row["calibration"].values():
                if not isinstance(stats, dict) or "bins" not in stats:
                    continue
                cells = stats.pop("bins")
                bins = coarsen(cells)
                # Exact ECE combined with signed bias can invert a singleton
                # residual even if its partition is withheld.
                if stats.get("ece") is not None:
                    stats["ece"] = round(stats["ece"], 3)
                if sum(r[2] for r in bins) != row["valid"] and row["valid"] >= MIN_BIN:
                    raise ValueError("Incomplete reliability partition")
                if "deciles" in stats:
                    # Avoid releasing overlapping breakdowns of the same scores.
                    if row["valid"] < 10 * MIN_BIN:
                        del stats["deciles"]
                    else:
                        bins = []
                stats["interval_bins"] = bins
                counts["series"] += 1
                counts["published_bins"] += len(bins) + len(stats.get("deciles", ()))
    if not counts["series"]:
        raise ValueError("No calibration tables")
    return out, counts


def vet(aggregates):
    """Fail closed on unreviewed structure, large arrays or row-level metadata."""
    prohibited = {
        "id",
        "ids",
        "row",
        "label",
        "labels",
        "input_ids",
        "text",
        "content",
        "prompt",
        "raw",
        "histogram",
        "bins",
        "source_id",
        "example_id",
        "group_id",
        "draft",
        "drafts",
        "draws",
        "sequences",
        "bootstrap_samples",
        "scores",
        "generations",
        "responses",
    }

    def visit(x, name):
        if isinstance(x, dict):
            unexpected = prohibited.intersection(x)
            if type(x.get("bins")) is int and 0 < x["bins"] <= 2000:
                unexpected.discard("bins")  # scalar count of occupied cells, never their contents
            if unexpected:
                raise ValueError(f"Review fields in {name}: {unexpected}")
            for k, item in x.items():
                if len(k) > 96 or k.startswith(("/", "file:", "http")):
                    raise ValueError("Check dictionary keys")
                visit(item, k)
        elif isinstance(x, (tuple, list)):
            if len(x) > 16 or any(isinstance(r, dict) for r in x):
                raise ValueError(f"Review vector {name}")
            if name == "interval_bins" and any(r[2] < MIN_BIN or len(r) != 5 for r in x):
                raise ValueError("Sparse bins in public derivative")
            for val in x:
                visit(val, "element")
        elif isinstance(x, str):
            if len(x) > 360 or "\n" in x or x.startswith(("/", "file:", "http")):
                raise ValueError(f"Review text in {name}")
        elif x is not None and not (isinstance(x, (float, int)) and math.isfinite(x)):
            raise ValueError(f"Review types in {name}")

    visit(aggregates, "reports")


def main():
    # The locked estimators run in full. Only the output directory of the
    # complete tables and the public serialization have changed.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
    import estimate
    from binding import X, V, WORK, put
    from common import digest
    from estimate import SEED, REPS, release, write_aggregates

    safe = WORK / "private" / "unabridged"
    reports, audits, histogram = estimate.compute(release.analysis_inputs())
    put(release.JOIN / "joint_frequencies.json", histogram)
    original = write_aggregates(reports, audits, (safe / "x", safe / "v"))
    header = dict(seed=SEED, resamples=REPS, join=release.verify(), signed_intervals=audits["main"])
    put(safe / "manifest.json", dict(**header, reports=original))
    derivative, detail = restrict(reports)
    vet(dict(**derivative, audits=audits))
    saved = write_aggregates(derivative, audits, (X / "results", V / "results"))
    if {k for k in original if saved[k] != original[k]} != {"swaps", "routing"}:
        raise ValueError("Unexpected change in serialized reports")
    put(
        X / "results/manifest.json",
        dict(
            **header,
            reports=saved,
            disclosure=detail,
            private_manifest_sha256=digest(safe / "manifest.json"),
        ),
    )
    print(audits["main"], flush=True)


if __name__ == "__main__":
    main()
