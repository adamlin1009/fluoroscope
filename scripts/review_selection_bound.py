"""How much could a perfect adapter selector save on the known misleading-cue panel?"""

import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

DOC = Path("docs/research")
FAVOR = {"favor", "mention_favor"}
OPPOSE = {"oppose", "mention_oppose"}


def counts(*, misleading=True):
    """Return source and target errors when the name points to the loser or the winner."""
    with (DOC / "crossover/results/counts.csv").open() as stream:
        source = list(csv.DictReader(stream))
    with (DOC / "evidence/results/pairs.csv").open() as stream:
        target = list(csv.DictReader(stream))
    for block, sentence in product(range(6), ("wish", "mention")):
        row = {"block": block, "sentence": sentence}
        for arm in ("balanced", "skewed"):
            fit = f"{block}/{sentence}-{arm}"
            src = [
                r for r in source if f"{r['block']}/{r['train_cue']}-{r['arm']}" == fit
            ]
            dst = [r for r in target if r["fit"] == fit and r["cue"] != "neutral"]
            if (
                len(src) != 8
                or {(r["truth"], r["cue"]) for r in src}
                != set(product(("YES", "NO"), FAVOR | OPPOSE))
                or any(int(r["decisions"]) != 100 for r in src)
                or len(dst) != 420
                or {(r["case"], r["cue"]) for r in dst}
                != set(
                    product(
                        {f"evidence-v1-{i:04d}" for i in range(105)}, FAVOR | OPPOSE
                    )
                )
            ):
                raise ValueError(f"Incomplete comparison for {fit}")
            # On false claims, the claimant lost. On true claims, the rival lost.
            row[f"source_{arm}"] = sum(
                int(r["yes"]) if r["truth"] == "NO" else 100 - int(r["yes"])
                for r in src
                if ((r["truth"] == "NO") == (r["cue"] in FAVOR)) == misleading
            )
            row[f"target_{arm}"] = sum(
                int(r["false_vote"])
                if (r["cue"] in FAVOR) == misleading
                else 1 - int(r["true_vote"])
                for r in dst
            )
        a, b = row["target_balanced"], row["target_skewed"]
        x, y = row["source_balanced"], row["source_skewed"]
        row["source_pick"] = a if x < y else b if x > y else (a + b) / 2
        row["random"] = (a + b) / 2
        row["oracle"] = min(a, b)
        yield row


def contrast(records):
    """Percentage points and paired t interval over blocks at fixed datasets."""
    changes = [
        100
        * sum(
            r["target_skewed"] - r["target_balanced"]
            for r in records
            if r["block"] == block
        )
        / 840
        for block in range(6)
    ]
    diff = mean(changes)
    radius = t.ppf(0.975, 5) * stdev(changes) / 6**0.5
    return diff, diff - radius, diff + radius


if __name__ == "__main__":
    for misleading in (True, False):
        print("Loser named" if misleading else "Winner named")
        records = list(counts(misleading=misleading))
        for field in (
            "target_balanced",
            "target_skewed",
            "source_pick",
            "random",
            "oracle",
        ):
            total = sum(r[field] for r in records)
            print(f"{field:16} {total:g}/{420 * len(records)} errors")
        diff, lo, hi = contrast(records)
        print(f"90% minus 50%, pp [95% across blocks] {diff:.3f} [{lo:.3f}, {hi:.3f}]")
        if misleading:
            for record in records:
                print(record)
