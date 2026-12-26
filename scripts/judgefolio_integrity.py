"""Post-freeze cross-check using identifiers, counts and seeds only.

No reference or response column is used. This cannot detect textual overlap
between differently named records. Run on the retained external artifacts.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

FOLDER = Path("artifacts/reviewer/judgefolio")
RECORD = Path("docs/research/judgefolio")


def rows(file):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def items(file):
    return {r["item_id"] for r in rows(file)}


def verify_counts(raw, tags, seed, kind):
    identities, slots = np.unique(tags, return_inverse=True)
    n = len(identities)
    with np.load(raw / "calculations.npz") as store:
        np.testing.assert_array_equal(tags, store["cluster"])
        pilots = np.stack(
            [np.bincount(slots[store[f"audit_{s}"]], minlength=n) for s in range(20)]
        )
        trials = np.stack(
            [np.bincount(slots[store[f"ev_{s}"]], minlength=n) for s in range(20)]
        )
    if np.any(pilots * trials) or not (trials + pilots == np.bincount(slots)).all():
        raise ValueError("Overlapping, incomplete or broken cluster")
    salt, total = (610217, 5000) if kind == "fixed" else (610218, 2000)
    rng = np.random.default_rng((salt, seed))
    with np.load(raw / (kind + ".npz")) as f:
        target = f["count"]
        if target.shape != (total, n):
            raise ValueError("Wrong replicate array")
        start = discarded = 0
        while start < total:
            mult = rng.multinomial(n, [1 / n] * n, size=total - start)
            take = (trials @ mult.T > 0).all(axis=0)
            if kind == "refit":
                take &= (pilots @ mult.T >= 100).all(axis=0)
            nrows = int(take.sum())
            np.testing.assert_array_equal(target[start : start + nrows], mult[take])
            start += nrows
            discarded += int((~take).sum())
            if discarded > 100 * total:
                raise ArithmeticError("Infeasible sampling law")
        if discarded != f["rejected"]:
            raise ValueError("Redraw mismatch")
    return total, discarded


def run(raw, tables, output):
    files = FOLDER / "data" / "votes"
    meta = {r["task"]: r for r in rows(FOLDER / "data" / "tasks.csv")}
    registry = {r["task"]: r for r in rows(RECORD / "seeds.csv")}
    training = {
        t: items(files / "train" / f"{t}.csv")
        for t, r in registry.items()
        if r["part"] == "train"
    }
    inventory = rows(tables / "inventory.csv")
    if len(inventory) != 12 or len(training) != 75:
        raise ValueError("Expected full archive")
    results = []
    for task in inventory:
        name = task["task"]
        row = registry[name]
        references = task["history"].split()
        expected = {
            t
            for t in training
            if registry[t]["source"] != row["source"]
            and t not in row["exclusions"].split()
        }
        if set(references) != expected or len(references) != len(expected):
            raise ValueError("History differs from released exclusion rules")
        check = rows(files / "test" / f"{name}.csv")
        tags = np.array([int(b["cluster"]) for b in check])
        test = {b["item_id"] for b in check}
        ids = set().union(*(training[t] for t in references))
        result = {
            "task": name,
            "assessment_and_pilot_ids": len(test),
            "training_ids": len(ids),
            "shared_ids": len(test & ids),
            "history_tasks": len(references),
            "history_references": sum(
                int(meta[t]["n_items_majority"]) for t in references
            ),
        }
        for scheme in ("fixed", "refit"):
            result[scheme], result[scheme + "_redraws"] = verify_counts(
                raw / name, tags, int(row["split"]), scheme
            )
        results.append(result)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(
        len(results),
        "task records checked, shared IDs",
        sum(r["shared_ids"] for r in results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
