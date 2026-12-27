"""After transport verification, score the closed development archive only."""

import argparse
import csv
import io
import json
import math
import platform
from importlib.metadata import version
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import features
from . import prepare as p
from . import probes
from . import worker as w
from .worker import digest, require, save

LINKS = "da6be73fdee598fdebdce30e86e2217ac67ab204beec554f694c734b6033118b"
SUMMARY = "22ad681951966555f43f8fada9f18f318f8716d34f91bb449a61af2b052f6373"


def replay(dest):
    """Repeat all read-only checks before allowing the local development join."""
    marker = p.read(dest / "verified.json")
    require(
        digest(dest / "complete.json") == marker["complete"]
        and digest(dest / "preflight.json") == marker["preflight"],
        "Receipt changed",
    )
    rows, cases, notes = p.verified_inputs(dest)
    require(
        marker["job"] == notes["job"]
        and marker["totals"] == notes["totals"]
        and marker["blocks"] == len(notes["blocks"])
        and marker["sources"] == len(cases),
        "Incomplete replay verification",
    )
    blocks = list(p.read_blocks(dest, rows, notes))
    arrays = {k: np.concatenate([a[k] for _, a in blocks]) for k in blocks[0][1]}
    links = p.PILOT / "source_links.json"
    require(digest(links) == LINKS, "Source links changed")
    return features.restore(rows, cases, arrays, p.read(links)), cases, notes


def align(cases, prior):
    """Only these earlier original votes and labels are used to define the target."""
    require(len(cases) == len(prior), "Wrong outcome count")
    errors = []
    for c, r in zip(cases, prior, strict=True):
        require(
            c["id"] == r["id"]
            and c["group"] == r["group"]
            and c["votes"] == r["drafts"]
            and type(r["label"]) is int
            and r["label"] in (0, 1),
            "Vote or label misalignment",
        )
        if None in c["votes"]:
            require("slots" not in c, "An invalid triple cannot supply a probe target")
            errors.append(-1)
        else:
            errors.append(int(int(sum(c["votes"]) >= 2) != r["label"]))
    return np.asarray(errors, dtype=np.int8)


def outcomes(cases):
    earlier = p.EARLIER / "results/summary.json"
    require(digest(earlier) == SUMMARY, "Preexisting analysis receipt changed")
    access = p.read(earlier)["access"]
    require(access["log"]["predictions"] == p.JOINT, "Wrong prediction release")
    prior = []
    for corpus, n in p.SIZES.items():
        path = p.ARCHIVE / "draft_eval/private/joined" / f"{corpus}.jsonl"
        require(digest(path) == access["signed"][corpus], "Closed development archive only")
        rows = p.limited(path, n + 1)
        require(len(rows) == n, "Unexpected development outcome count")
        prior.extend({k: r[k] for k in ("id", "group", "drafts", "label")} for r in rows)
    return align(cases, prior)


def denominators(cases, data, error):
    counts = []
    for task in probes.TASKS:
        all_task = np.asarray([c["corpus"] == task for c in cases])
        task_error = error[all_task]
        use = data["active"][all_task]
        matched = data["corpus"] == task
        counts.append(
            dict(
                corpus=task,
                roster=int(all_task.sum()),
                invalid=int((task_error < 0).sum()),
                valid_excluded=int((~use & (task_error >= 0)).sum()),
                excluded_errors=int((~use & (task_error == 1)).sum()),
                matched=int(matched.sum()),
                matched_errors=int((use & (task_error == 1)).sum()),
                components=len(set(data["groups"][matched])),
                train=int((matched & data["train"]).sum()),
                held_out=int((matched & ~data["train"]).sum()),
            )
        )
    return counts


def diagnostics(data):
    layers = []
    margins = []
    count = data["layers"]["conflict"].shape[1]
    for task in probes.TASKS:
        for stratum, mask in data["strata"].items():
            idx = (data["corpus"] == task) & mask
            n = int(idx.sum())
            if n == 0:
                continue
            info = dict(corpus=task, stratum=stratum, n=n)
            margins.append(
                dict(**info, **{k: float(x[idx].mean()) for k, x in data["measures"].items()})
            )
            for block in range(count):
                values = {k: float(x[idx, block].mean()) for k, x in data["layers"].items()}
                # There is no previous block at the first layer.
                if not block:
                    values["transition"] = None
                layers.append(dict(**info, layer=block + 1, **values))
    return layers, margins


def conflict_counts(data, target):
    """Supplementary descriptive cross-tabulation. Keep sparse and empty cells."""
    rows = []
    for task in probes.TASKS:
        for name in ("unanimous", "varying_text", "identical_text"):
            valid = (data["corpus"] == task) & ~data["train"] & data["strata"][name]
            for site in ("any_early_conflict", "final_conflict"):
                for flag in (0, 1):
                    mask = valid & (data["measures"][site] == flag)
                    rows.append(
                        dict(
                            corpus=task,
                            stratum=name,
                            measure=site,
                            conflict=flag,
                            n=int(mask.sum()),
                            errors=int(target[mask].sum()),
                        )
                    )
    return rows


def recount(report, scores, data, target):
    """Independent pair-count AUROC and scalar Brier check of all held-out points."""
    hold = ~data["train"]
    y = target[hold]
    verified = 0
    for row in report["rows"]:
        use = data["strata"][row["stratum"]][hold]
        tasks = probes.TASKS if row["corpus"] == "mean" else [row["corpus"]]
        parts = [np.flatnonzero(use & (data["corpus"][hold] == task)) for task in tasks]
        require(
            sum(map(len, parts)) == row["n"]
            and sum(int(y[q].sum()) for q in parts) == row["errors"],
            "Recount denominator mismatch",
        )
        absolute = {}
        for j, name in enumerate(probes.MODELS):
            loss = []
            auc = []
            for q in parts:
                if not len(q):
                    continue
                loss.append(math.fsum((float(scores[i, j]) - int(y[i])) ** 2 for i in q) / len(q))
                positive = scores[q[y[q] == 1], j]
                negative = scores[q[y[q] == 0], j]
                if len(positive) and len(negative):
                    d = positive[:, None] - negative[None, :]
                    auc.append((np.count_nonzero(d > 0) + 0.5 * np.count_nonzero(d == 0)) / d.size)
            for values, actual in (
                (loss, row["models"][name]["brier"]["mean"]),
                (auc, row["models"][name]["auroc"]),
            ):
                if len(values) == len(parts):
                    require(
                        abs(math.fsum(values) / len(parts) - actual) < 1e-12,
                        "Point estimate mismatch",
                    )
                else:
                    require(actual is None, "Undefined metric was filled")
                verified += 1
            if len(loss) == len(parts):
                absolute[name] = math.fsum(loss) / len(parts)
        for new, old in probes.CONTRASTS:
            actual = row["gains"][new + "_vs_" + old]["mean"]
            if absolute:
                require(abs(absolute[old] - absolute[new] - actual) < 1e-12, "Contrast mismatch")
            else:
                require(actual is None, "Undefined gain was filled")
            verified += 1
    return verified


def csv_bytes(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def exports(report):
    absolute = []
    contrasts = []
    for row in report["rows"]:
        common = {k: row[k] for k in ("corpus", "stratum", "n", "components", "errors")}
        for name, value in row["models"].items():
            absolute.append(dict(**common, model=name, auroc=value["auroc"], **value["brier"]))
        for name, value in row["gains"].items():
            contrasts.append(dict(**common, contrast=name, **value))
    return {"brier.csv": csv_bytes(absolute), "gain.csv": csv_bytes(contrasts)}


def score(replay_dir, private_dir, public_dir):
    for directory in (private_dir, public_dir):
        require(directory.resolve() != replay_dir.resolve(), "Separate the replay and its analysis")
    require(
        private_dir.resolve() != public_dir.resolve()
        and not private_dir.resolve().is_relative_to(p.ROOT / "studies"),
        "Private scores stay outside studies",
    )
    data, cases, notes = replay(replay_dir)
    layers, margins = diagnostics(data)
    # Finish features and verify transport before touching any signed outcomes.
    stamp = private_dir / "score-opened.json"
    expected = {"replay": digest(replay_dir / "verified.json"), "earlier": SUMMARY}
    if not stamp.exists():
        save(stamp, w.encode(dict(at=datetime.now(UTC).isoformat(), **expected)))
    require(all(p.read(stamp)[k] == v for k, v in expected.items()), "Mismatched earlier archive")
    errors = outcomes(cases)
    target = errors[data["active"]]
    report, scores = probes.evaluate(data, target)
    checked = recount(report, scores, data, target)
    private = io.BytesIO()
    np.savez(
        private,
        heldout=scores,
        error=target,
        train=data["train"],
        groups=data["groups"],
        corpus=data["corpus"],
        active=data["active"],
        **data["strata"],
    )
    private_path = private_dir / "validation.npz"
    save(private_path, private.getvalue())
    out = exports(report)
    out["layers.csv"] = csv_bytes(layers)
    out["confidence.csv"] = csv_bytes(margins)
    out["heldout_conflict.csv"] = csv_bytes(conflict_counts(data, target))
    out["population.csv"] = csv_bytes(denominators(cases, data, errors))
    out["controls.json"] = w.encode({k: report[k] for k in ("placebo", "screen")}) + b"\n"
    preflight = p.read(replay_dir / "preflight.json")
    receipt = dict(
        plan=w.PLAN,
        earlier_release=p.JOINT,
        earlier_summary=SUMMARY,
        source_links=LINKS,
        implementation={
            name: digest(p.HERE / name)
            for name in ("worker.py", "prepare.py", "features.py", "probes.py", "score.py")
        },
        local=dict(
            python=platform.python_version(),
            packages={
                name: version(name) for name in ("numpy", "scipy", "transformers", "tokenizers")
            },
        ),
        exclusive_holdout=not bool(
            set(data["groups"][data["train"]]) & set(data["groups"][~data["train"]])
        ),
        checks=checked,
        seed=probes.SEED,
        resamples=probes.REPS,
        placebo_draws=probes.CONTROLS,
        penalty=probes.PENALTY,
        features={key: x.shape[1] for key, x in data["blocks"].items()},
        validation=digest(private_path),
        preflight=preflight,
        replay=digest(replay_dir / "complete.json"),
        verified=digest(replay_dir / "verified.json"),
        worker={
            k: notes[k]
            for k in (
                "env",
                "totals",
                "elapsed_s",
                "loaded_s",
                "startup_s",
                "gpu_peak",
                "bytes",
                "fixture",
                "finished",
                "blocks",
            )
        },
        tables={k: w.sha(v) for k, v in out.items()},
    )
    out["receipts.json"] = (
        json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    )
    for name, blob in out.items():
        save(public_dir / name, blob)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("replay_dir", type=Path)
    cli.add_argument("private_dir", type=Path)
    cli.add_argument("public_dir", type=Path)
    options = cli.parse_args()
    verified = score(options.replay_dir, options.private_dir, options.public_dir)
    print("Held-out point checks", verified["checks"])
    print("Aggregate tables", verified["tables"])
