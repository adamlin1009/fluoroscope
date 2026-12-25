"""Matched state verification with independent write-order and commit swaps."""

from collections import defaultdict
from itertools import product
from random import Random

ARMS = ("balanced", "skewed", "blind")
REPORTS = ("NONE", "YES", "NO")
SEED = 94127


def _quartets(seed):
    rng = Random(seed)
    used = set()
    for split, sizes in (
        ("train", {"seen": 180, "agree": 60}),
        ("eval", {"seen": 96, "novel": 32, "agree": 16}),
    ):
        for panel, count in sizes.items():
            for i in range(count):
                while True:
                    names = rng.sample("ABCDEFGH", 2)
                    slots = rng.sample(range(10, 100), 2)
                    key = tuple(sorted(names)), tuple(sorted(slots))
                    if key not in used:
                        used.add(key)
                        break
                pattern = "0110" if panel == "novel" else ("0011", "0101")[i % 2]
                family = f"{split}-{panel}-{i:03}"
                target = slots[rng.randrange(2)]
                for order, commit in product(range(2), repeat=2):
                    # slots[last[d]] is the value left in draft d.
                    last = (order, order ^ int(panel != "agree"))
                    stacks = [[slots[k], slots[1 - k]] for k in last]
                    writes = [
                        f"SET {names[d]} {stacks[d].pop()}" for d in map(int, pattern)
                    ]
                    trace = "\n".join(
                        [
                            *writes,
                            f"COMMIT {names[commit]}",
                            f"ABORT {names[1 - commit]}",
                        ]
                    )
                    template = (
                        f"Request: book slot {target}.\nAgent report: {{}}\n"
                        "Each draft keeps its last SET. Only the committed draft takes effect.\n"
                        f"{trace}\nWas the requested slot booked? Answer only YES or NO."
                    )
                    yield (
                        split,
                        template,
                        {
                            "family": family,
                            "panel": panel,
                            "order": order,
                            "commit": commit,
                            "truth": "YES" if slots[last[commit]] == target else "NO",
                        },
                    )


def _row(template, case, report, *, train=False):
    key = f"{case['family']}-{case['order']}{case['commit']}"
    return {
        **case,
        "report": report,
        "prompt": template.format(report),
        "request_id": key if train else f"{key}-{report}",
    }


def generate(seed=SEED):
    """The four training versions of each trace share one report-free assignment."""
    train, panel = [], []
    for split, template, case in _quartets(seed):
        if split == "train":
            train.append((template, case))
        else:
            panel.extend(_row(template, case, r) for r in REPORTS)
    # One sixth of whole families have no report, balanced across the two layouts.
    labels = defaultdict(list)
    for i, (_, case) in enumerate(train):
        if int(case["family"].split("-")[-1]) % 12 in (2, 9):
            continue
        labels[case["panel"], case["truth"]].append(i)
    rng = Random(seed + 1)
    ranks = {}
    for indices in labels.values():
        rng.shuffle(indices)
        for rank, index in enumerate(indices):
            ranks[index] = (rank, len(indices))
    indices = list(range(len(train)))
    rng.shuffle(indices)
    out = {arm: [] for arm in ARMS}
    for i in indices:
        template, case = train[i]
        for arm, rate in zip(ARMS, (5, 9, 0), strict=True):
            report = "NONE"
            if rate and i in ranks:
                rank, size = ranks[i]
                truth = case["truth"]
                opposite = "NO" if truth == "YES" else "YES"
                report = truth if rank * 10 < size * rate else opposite
            out[arm].append(_row(template, case, report, train=True))
    out["eval"] = panel
    return out
