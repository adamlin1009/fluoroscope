"""Put the pre-existing Qwen comparisons beside the named first-three replication.

Never pool studies. Extract only published contrasts and denominators. The initial
paper's complete-grid question has a different denominator from split review.
"""

import argparse
import csv
import json

from .evidence import HERE, ROOT, V, ci_equal, close, digest, load_file

OLDER = ROOT / "studies/draft_eval/report/tables"
SOURCE = HERE / "earlier.json"
TASKS = ("tabfact", "boolq")
SHA = dict(
    adaptive="a401638d74275298b5a5d482b585379fe2348d982a0e33fb431b0ae05366a343",
    original="4cca5f5942fdd525e174a708dcfda3db164c0d9becf3bd29727d17c7c68552a8",
    policies="ea3710936760eecd8b8230f711cc02089d46d474c73827d27e59a91d983ff16f",
)
REPEAT = {"writer3": "writer", "random": "random", "always_review": "distributed"}


def extract():
    def rows(key):
        path = OLDER / (key + ".csv")
        if digest(path) != SHA[key]:
            raise ValueError("Another release")
        with path.open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    scores = {(r["task"], r["policy"]): r for r in rows("policies")}
    dev = load_file(V / "predictor/validation/counts.json")
    summary = {"archive_sha256": SHA, "writer": "qwen", "by_task": {}}
    for task in TASKS:
        n = int(scores[task, "writer"]["n"])
        c = dev[task]
        if n != c["n"]:
            raise ValueError("Earlier frame")
        close(n * float(scores[task, "writer"]["incorrect"]) / 1000, c["errors"], "Errors")
        rec = {"inputs": n}
        for key, policy in REPEAT.items():
            (row,) = [
                r
                for r in rows("adaptive")
                if r["task"] == task
                and r["contrast"] == "adaptive_minus_" + policy
                and r["metric"] == "correct"
            ]
            rec[key] = [100 * float(row[x]) for x in ("mean", "low", "high")]
            advantage = (
                float(scores[task, "adaptive"]["correct"]) - float(scores[task, policy]["correct"])
            ) / 10
            close(rec[key][0], advantage, "Earlier yield")
        (pair,) = [
            r
            for r in rows("original")
            if r["task"] == task and r["contrast"] == "primary_distinct_minus_shared"
        ]
        rec["distributed_minus_shared"] = [
            float(pair[x]) for x in ("effect_pp", "lower_pp", "upper_pp")
        ]
        rec["grids"] = int(pair["n"])
        summary["by_task"][task] = rec
    return summary


def display(e):
    previous = load_file(SOURCE)
    if previous["archive_sha256"] != SHA:
        raise ValueError("Compare to the original release")
    for task in TASKS:
        p = e.panel(task, "qwen", "first3")
        a = p["assignment"]
        ci_equal(
            a["complete"]["correct"], a["complete_triples"]["correct"], "First-three assignment"
        )
        n = p["counts"]["sources"]
        grids = n * p["rates"]["complete"][0] / 100
        close(grids, round(grids), "Count of complete grids")
        old = previous["by_task"][task]
        for key in (*REPEAT, "distributed_minus_shared"):
            assignment = key == "distributed_minus_shared"
            yield (
                task,
                key,
                old["grids" if assignment else "inputs"],
                round(grids) if assignment else n,
                old[key],
                a["complete"]["correct"] if assignment else p["review_minus"][key]["correct"],
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true")
    summary = extract()
    if cli.parse_args().record:
        with SOURCE.open("x") as f:
            f.write(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    if summary != load_file(SOURCE):
        raise ValueError("Different earlier evidence")
    print("Matched all earlier endpoints to the public development records")
