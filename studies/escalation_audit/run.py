"""Offline EA1. Frozen rules in, aggregate tables out. No services or training."""

import argparse
import csv
import hashlib
import io
import json
import time
from collections import defaultdict

import numpy as np

from .bank import OUT, archive, public, source_index
from .feedback import NEW
from .fetch import BLOBS, fetch, verify
from .frontier import parameters
from .outcomes import (
    identified,
    metric_average,
    metric_rows,
    sample_prices,
    scorecard,
    transfer,
    truth_and_cost,
)
from .planning import CFG, HERE, config, development, gates, trials
from .profiles import all_profiles
from .randomization import TRIALS, partial_replay
from .stress import broken, label_bounds, proxy, rare

RESULTS = HERE / "results"
MAIN = OUT[:3]
SCENARIOS = ("development", "turnover", "composition", "archive")


def challenge(bank, cfg, seed, boot_seed):
    output = {}
    schedule = all_profiles(bank, cfg)
    ci, exposure = truth_and_cost(bank, cfg, boot_seed, cfg["bootstrap_reps"])
    output["estimates"] = metric_rows(ci)
    output["traffic"] = exposure
    output["panels"] = scorecard(bank)
    output["efficiency"] = sample_prices(bank, schedule)
    output["assignment"], output["resources"] = partial_replay(
        bank, schedule, seed, cfg["replay_trials"]
    )
    if bank.roster != "archive":
        output["identified"] = [identified(bank)]
        output["transport"] = transfer(bank, schedule, cfg)
        output["stress"] = broken(bank, cfg)
    output["labels"] = label_bounds(
        bank, bank.shared_new if bank.roster == "archive" else NEW
    )
    return output, ci


def check_cells():
    seen = set()
    rows = []
    for t in BLOBS:
        key, g = source_index(t)
        if seen.intersection(key):
            raise ValueError("duplicate prompts across assessment and development")
        seen.update(key)
        rows.append(
            {
                "task": t,
                "items": len(g),
                "unique_questions": len(set(key)),
                "groups": int(g.max() + 1),
                "max_group": int(np.bincount(g).max()),
                "sha256": verify(fetch(t), t),
            }
        )
    return rows


def run(dev_only=False, skip_archive=False):
    start = time.monotonic()
    cfg = config()
    if cfg["replay_trials"] != TRIALS:
        raise ValueError("wrong replay horizon")
    output = defaultdict(list)
    if not dev_only:
        output["population"] = check_cells()
    output["frontier"] = [
        parameters(h)
        for h in sorted(
            set(
                [0.001, 0.005, 0.0075, 15 / 47, 5 / 6]
                + [i / 100 for i in range(1, 101)]
            )
        )
    ]
    output["rare"] = rare(cfg)
    output["simulations"] = trials(cfg)
    output["gates"] = gates(output["simulations"])

    def frames():
        yield from development()
        if dev_only:
            return
        for scenario in ("turnover", "composition"):
            for t in OUT:
                yield public(t, scenario)
        if not skip_archive:
            yield from archive()

    pooled = defaultdict(list)
    for idx, bank in enumerate(frames()):
        print(f"{bank.roster} {bank.task} n={bank.n} g={bank.g}", flush=True)
        rows, ci = challenge(
            bank, cfg, cfg["replay_seed"] + idx, cfg["bootstrap_seed"] + idx
        )
        for name, table in rows.items():
            output[name].extend(
                dict(task=bank.task, roster=bank.roster, **r) for r in table
            )
        if bank.task in MAIN or bank.roster == "archive":
            pooled[bank.roster].append(ci)
        if bank.task == "jigsaw":
            output["jigsaw"].extend(proxy(bank.roster))
    for roster, ds in pooled.items():
        category = "five_tasks" if roster == "archive" else "three_tasks"
        assert len(ds) == (5 if roster == "archive" else 3)
        output["estimates"].extend(
            dict(task=category, roster=roster, **row)
            for row in metric_rows(metric_average(ds))
        )
    print(f"Analysis elapsed {time.monotonic() - start:.1f}s", flush=True)
    return output


def val(x):
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            return ""
        return str(round(float(x), 12) + 0.0)
    return x


def table_bytes(rows):
    buf = io.StringIO()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: val(v) for k, v in row.items()})
    return buf.getvalue().encode("utf-8")


def sha(s):
    return hashlib.sha256(s).hexdigest()


def save(tables, directory, check=False, public_only=False):
    directory.mkdir(parents=True, exist_ok=True)
    checksum = {}
    for name, table in tables.items():
        data = table_bytes(table)
        path = directory / (name + ".csv")
        if check:
            source = path.read_bytes()
            if public_only and b"roster" in source.splitlines()[0]:
                part = [
                    r
                    for r in csv.DictReader(io.StringIO(source.decode()))
                    if r["roster"] != "archive"
                ]
                source = table_bytes(part)
            if source != data:
                raise ValueError(f"aggregate mismatch: {name}")
        else:
            path.write_bytes(data)
        checksum[name] = sha(data)
    receipt = directory / "checksums.json"
    contents = (
        json.dumps(
            {"config": sha(CFG.read_bytes()), "tables": checksum},
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    if check:
        if not public_only and receipt.read_text() != contents:
            raise ValueError("changed manifest")
    else:
        receipt.write_text(contents)
    print("Verified" if check else "Saved", len(tables), "aggregate tables", flush=True)


def verify_aggregate(directory):
    manifest = json.loads((directory / "checksums.json").read_text())
    if sha(CFG.read_bytes()) != manifest["config"]:
        raise ValueError("changed configuration")
    for name, checksum in manifest["tables"].items():
        if sha((directory / (name + ".csv")).read_bytes()) != checksum:
            raise ValueError(f"changed {name}")
    print("Verified", len(manifest["tables"]), "table checksums")


if __name__ == "__main__":
    from .fetch import CACHE

    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--dev", action="store_true")
    which.add_argument(
        "--public",
        action="store_true",
        help="verify all ProEval and synthetic results, without X1",
    )
    which.add_argument("--aggregates", action="store_true")
    which.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.aggregates:
        verify_aggregate(RESULTS)
    elif args.dev:
        save(run(dev_only=True), CACHE / "development")
    else:
        save(
            run(skip_archive=args.public),
            RESULTS,
            args.public or args.check,
            args.public,
        )
