"""Measure the conditional effect of order assignment using paired outcomes."""

import argparse
import csv
import gzip
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from order_cases import MEMBERS, SIZES, STUDY, key
from order_infer import REPEAT, atomic, digest, record

from fluoroscope.order_assignment import (
    NAMES,
    assign,
    ballots,
    best_member_bound,
    check_votes,
    decomposition,
    majority,
    maximizers,
    paired_bound,
    probability_correct,
    switch_cells,
)

AUDITS = 4096
DRAWS = 4000


def write_table(path, records):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    for r in records:
        writer.writerow(
            {
                k: f"{v:.10f}" if isinstance(v, (float, np.floating)) else v
                for k, v in r.items()
            }
        )
    atomic(path, buf.getvalue().encode())


def readlines(path):
    return [json.loads(r) for r in path.read_bytes().splitlines()]


@dataclass
class Task:
    ids: list[str]
    labels: np.ndarray  # target axis X,Y
    margins: np.ndarray  # county x target x member x orientation (A minus B)

    def __post_init__(self):
        n = len(self.ids)
        if (
            not n
            or len(set(self.ids)) != n
            or self.labels.shape != (n, 2)
            or self.margins.shape != (n, 2, 3, 2)
        ):
            raise ValueError("Misaligned county arrays")
        if (
            not np.isin(self.labels, [0, 1]).all()
            or not np.all(self.labels.sum(axis=1) == 1)
            or not np.isfinite(self.margins).all()
        ):
            raise ValueError("Bad labels or scores")

    @property
    def v(self):
        return votes(self.margins)


def votes(margins):
    # The displayed first slot wins ties. Convert to larger-number identity.
    return check_votes((margins.reshape(-1, 3, 2) < 0) ^ np.array([False, True]))


def load(work, split):
    manifest = json.loads((STUDY / "inputs.json").read_bytes())
    expected = json.loads((STUDY / "sources.json").read_bytes())
    paths = [work / f"{split}{suffix}.jsonl" for suffix in ("", "-answers")]
    for path in paths:
        if digest(path) != manifest["files"][path.name]:
            raise ValueError("Source or answer manifest mismatch")
    rows, labels = map(readlines, paths)
    ids = [r["id"] for r in rows]
    if [r["id"] for r in labels] != ids or len(set(ids)) != len(ids):
        raise ValueError("Case identifiers changed")
    specs = {}
    scores = []
    native = []
    checks = []
    for member in MEMBERS:
        d = work / "inference" / split / member
        meta = json.loads((d / "source.json").read_bytes())
        summary = json.loads((d / "result.json").read_bytes())
        weights = meta["weights"]
        spec = expected[member]
        if (
            weights["repo"] != spec["repo"]
            or weights["revision"] != spec["revision"]
            or any(
                sha and sha != weights["sha256"][name]
                for name, (_, sha) in spec["files"].items()
            )
            or meta["prompts"] != manifest["files"][paths[0].name]
            or len(set(meta["letters"])) != 2
        ):
            raise ValueError("Model identity or prompts changed")
        for f, h in (
            ("scores.jsonl", summary["scores_sha256"]),
            ("repeat.jsonl", summary["repeat_sha256"]),
            ("tokens.jsonl.gz", meta["tokens"]),
        ):
            if digest(d / f) != h:
                raise ValueError(f"Invalid {member} {f}")
        specs[member] = summary["scores_sha256"]
        data = readlines(d / "scores.jsonl")
        rep = readlines(d / "repeat.jsonl")
        toks = [
            json.loads(x)
            for x in gzip.decompress((d / "tokens.jsonl.gz").read_bytes()).splitlines()
        ]
        if (
            [r["id"] for r in data] != ids
            or [r["id"] for r in toks] != ids
            or len(data) != summary["requests"]
        ):
            raise ValueError("Responses out of order")
        if any(
            len(t["tokens"]) != r["tokens"] for t, r in zip(toks, data, strict=True)
        ):
            raise ValueError("Wrong lengths")
        if any(
            len(toks[i]["tokens"]) != len(toks[i + 1]["tokens"])
            for i in range(0, len(ids), 2)
        ):
            raise ValueError("Swap changed prompt length")
        if len(rep) != REPEAT or {r["id"] for r in rep} != set(
            sorted(ids, key=lambda x: key("repeat", x))[:REPEAT]
        ):
            raise ValueError("Repeated subset changed")
        index = {r["id"]: r for r in data}
        if not all(
            math.isfinite(r[k])
            for r in data + rep
            for k in ["a", "b", "native_a", "native_b", "log_z"]
        ):
            raise ValueError("Nonfinite observations")
        margin = np.array([r["a"] - r["b"] for r in data])
        rounded = np.array([r["native_a"] - r["native_b"] for r in data])
        scores.append(margin)
        native.append(rounded)
        diffs = [
            r["a"] - r["b"] - index[r["id"]]["a"] + index[r["id"]]["b"] for r in rep
        ]
        checks.append(
            {
                "judge": member,
                "queries": len(data),
                "repeats": len(rep),
                "repeat_changes": sum(
                    (r["a"] >= r["b"]) != (index[r["id"]]["a"] >= index[r["id"]]["b"])
                    for r in rep
                ),
                "max_repeat_difference": max(map(abs, diffs)),
                "native_changes": int(((margin < 0) != (rounded < 0)).sum()),
                "ties": int((margin == 0).sum()),
                "native_ties": int((rounded == 0).sum()),
                "top_is_option": sum(r["top"] in meta["letters"] for r in data),
                "mean_native_mass": np.mean(
                    [
                        sum(
                            math.exp(r[k] - r["log_z"])
                            for k in ("native_a", "native_b")
                        )
                        for r in data
                    ]
                ),
                "tokens": summary["tokens"],
                "load_and_verify_seconds": summary["load_check_seconds"],
                "main_seconds": summary["main_seconds"],
                "tokens_per_second": summary["tokens"] / summary["main_seconds"],
                "total_seconds": summary["wall_seconds"],
                "sampled_driver_gib": summary["max_driver_bytes_after_batch"] / 2**30,
                "swapout_change": summary["swapouts_end"] - summary["swapouts_start"],
            }
        )
    tasks = {}
    for pos, task in enumerate(("net", "copy")):
        sub = [i for i, r in enumerate(ids) if r.split("-")[1] == task]
        block = [ids[i].split("-")[0] for i in sub[::4]]
        if len(block) != SIZES[split][pos] or [ids[i] for i in sub] != [
            f"{x}-{task}-{letter}-{o}"
            for x in block
            for letter in "XY"
            for o in range(2)
        ]:
            raise ValueError("Incomplete target or swap")
        y = np.asarray([labels[i]["correct"] for i in sub]).reshape(-1, 2, 2)
        if (y[:, :, 0] != y[:, :, 1]).any():
            raise ValueError("Changed truth between orders")
        for suffix, items in (("", scores), ("_native", native)):
            m = np.stack(items, axis=1)[sub].reshape(-1, 2, 2, 3).transpose(0, 1, 3, 2)
            tasks[task + suffix] = Task(block, y[:, :, 0], m)
    return tasks, checks, specs


def select(task):
    """Expected single-member policy under repeated 25-county audits."""
    v = task.v
    eligible = np.flatnonzero((np.ptp(v, axis=(1, 2)).reshape(-1, 2) > 0).any(axis=1))
    if len(eligible) < 25:
        return len(eligible), None, None
    correct = (
        (v == task.labels.reshape(-1, 1, 1)).sum(axis=2).reshape(-1, 2, 3).sum(axis=1)
    )
    rng = np.random.default_rng(26122601)
    draws = np.array([rng.choice(eligible, 25, replace=False) for _ in range(AUDITS)])
    scores = correct[draws].sum(axis=1)
    ties = scores == scores.max(axis=1, keepdims=True)
    # Sixth-units give exact totals even if many draws tie all three ways.
    units = ties * (6 // ties.sum(axis=1, keepdims=True))
    return len(eligible), units.sum(axis=0) / (6 * len(units)), units / 6


def rate(hit, weights):
    den = weights.sum()
    return float(hit @ weights / den) if den else None


def gate(tasks):
    pilot = tasks["net"]
    v = pilot.v
    w = assign(v)
    y = pilot.labels.ravel()
    active, member, answer, oppose = switch_cells(v)
    n = int(active.sum())
    hits = (answer == y).astype(float)
    hold = np.bincount(member[active], minlength=3)
    p = majority(v)
    single = v.mean(axis=-1)
    lookup = tasks["copy"]
    copy_accuracy = (lookup.v == lookup.labels.reshape(-1, 1, 1)).mean(axis=(0, 2))
    response = (v[::2] != v[1::2]).mean(axis=(0, 2))
    eligible, chosen, _ = select(pilot)
    bound = paired_bound((p @ w).reshape(-1, 2), p.mean(axis=1).reshape(-1, 2))[1]
    correct = int(hits[active].sum())
    enough = {
        "lookup": int((copy_accuracy >= 0.75).sum()) >= 2,
        "target_responsive": int((response >= 0.10).sum()) >= 2,
        "support": n >= 50,
        "distributed": int(hold.max()) * 10 < 9 * n,
        "audit": eligible >= 25,
        "stable_signal": n > 0 and 10 * abs(2 * correct - n) >= n,
        "paired_opportunity": bound >= 0.01 - 1e-12,
    }
    return {
        "pass": all(enough.values()),
        "gates": enough,
        "members": list(MEMBERS),
        "task_counties": len(pilot.ids),
        "lookup_counties": len(lookup.ids),
        "lookup_accuracy": copy_accuracy.tolist(),
        "change_with_target": response.tolist(),
        "informative_questions": n,
        "informative_correct": correct,
        "member_counts": hold.tolist(),
        "stable_accuracy": rate(hits, active),
        "opposed_accuracy": rate(hits, oppose @ w),
        "aligned_accuracy": rate(hits, active - (oppose @ w)),
        "opposition_by_scheme": oppose.sum(axis=0).tolist(),
        "paired_opportunity": bound,
        "schemes": list(NAMES),
        "assignment": w.tolist(),
        "stable_choice": maximizers(
            ((single == 1) | (single == 0)).sum(axis=0)
        ).tolist(),
        "eligible": eligible,
        "selection": chosen.tolist() if chosen is not None else None,
        "slot_shift": pilot.margins.mean(axis=(0, 1, 3)).tolist(),
    }


def probabilities(task, fit):
    v = task.v
    p = majority(v)
    q = v.mean(axis=2)
    margins = task.margins.reshape(-1, 3, 2)
    z = margins[:, :, 1] - margins[:, :, 0]
    twice = (z > 0) + 0.5 * (z == 0)
    out = {
        "assigned": p @ fit["assignment"],
        "independent": p.mean(axis=1),
        "shared": p[:, 0],
        "split": p[:, 1:].mean(axis=1),
        "stable_choice": q @ fit["stable_choice"],
        "coin": np.full(len(v), 0.5),
    }
    if fit["selection"] is not None:
        calibrated = votes(margins - np.array(fit["slot_shift"])[None, :, None]).mean(
            axis=2
        )
        for name, probabilities_one in (
            ("selected", q),
            ("selected_twice", twice),
            ("selected_centered", calibrated),
        ):
            out[name] = np.average(
                probabilities_one, axis=1, weights=fit["selection"]
            ).clip(0, 1)
    for j, member in enumerate(MEMBERS):
        out[member] = q[:, j]
        out[member + "_twice"] = twice[:, j]
    for j, name in enumerate(NAMES):
        out["order_" + name] = p[:, j]
    return out


def resample(ids, values):
    """All policies, targets, arms and query orders share every county draw."""
    n = len(ids)
    out = {}
    keys, groups = np.unique([i[:2] for i in ids], return_inverse=True)
    for label, seed in (("county", 26122602), ("state", 26122603)):
        rng = np.random.default_rng(seed)
        if label == "county":
            totals = values
            counts = np.ones(n)
        else:
            totals = np.zeros((len(keys), values.shape[1]))
            np.add.at(totals, groups, values)
            counts = np.bincount(groups)
        size = len(counts)
        weights = rng.multinomial(size, np.ones(size) / size, size=DRAWS)
        rates = (weights @ totals) / (weights @ counts)[:, None]
        out[label] = np.quantile(rates, [0.025, 0.975], axis=0)
        if label == "state":
            omitted = (values.sum(axis=0) - totals) / (n - counts[:, None])
            out["leave_out"] = np.vstack([omitted.min(axis=0), omitted.max(axis=0)])
    return out


def calls(name):
    if name == "coin" or name == "arithmetic":
        return 0
    if name in MEMBERS or name in ("selected", "stable_choice", "selected_centered"):
        return 1
    if name.endswith("_twice"):
        return 2
    return 3


def breakdown(task, fit):
    y = task.labels.ravel()
    v = task.v
    active, member, candidate, oppose = switch_cells(v)
    hit = (candidate == y).astype(float)
    prob = oppose @ fit["assignment"]
    delta = decomposition(v, y) @ fit["assignment"]
    rows = []
    for j, name in enumerate((*MEMBERS, "all")):
        group = active & (member == j) if j < 3 else active
        subset = np.flatnonzero(group)
        where = member[subset]
        fixed_other = v[subset ^ 1, where]
        persistent = ((fixed_other == candidate[subset, None]).all(axis=1)).sum()
        rows.append(
            {
                "member": name,
                "n": int(group.sum()),
                "correct": int(hit[group].sum()),
                "same_stable_answer_other_target": int(persistent),
                "opposed": float(prob[group].sum()),
                "opposed_correct": float(hit[group] @ prob[group]),
                "aligned": float((1 - prob[group]).sum()),
                "aligned_correct": float(hit[group] @ (1 - prob[group])),
                "contribution_pp": 100 * delta[group].sum() / len(y),
            }
        )
    return rows


def switch_cost(task, fit):
    """Operational coupling for corrections and harms, sharing the first judge's coin."""
    b = ballots(task.v)
    picks = b.sum(axis=3) >= 2
    truth = task.labels.ravel()[:, None, None]
    correct = picks == truth
    assigned = np.average(correct, axis=1, weights=fit["assignment"])
    rows = []
    for name, w in (
        ("shared", [1.0, 0, 0, 0]),
        ("independent", [0.25] * 4),
        ("split", [0.0, 1, 1, 1]),
    ):
        other = np.average(correct, axis=1, weights=w)
        # The schemes are drawn independently with common first orientation.
        gain = np.mean(assigned * (1 - other))
        loss = np.mean((1 - assigned) * other)
        rows.append(
            {
                "baseline": name,
                "corrected_pp": 100 * gain,
                "broken_pp": 100 * loss,
                "net_pp": 100 * (gain - loss),
            }
        )
    return rows


def summarize(task, fit):
    y = task.labels.ravel()
    raw = probabilities(task, fit)
    acc = {k: probability_correct(p, y) for k, p in raw.items()}
    acc["arithmetic"] = np.ones(len(y))
    primary = raw["assigned"].reshape(-1, 2)
    observed = acc["assigned"] - acc["independent"]
    exact = decomposition(task.v, y) @ fit["assignment"]
    if not np.allclose(observed, exact, atol=1e-12, rtol=0):
        raise ArithmeticError("Cell decomposition failed")
    n = len(task.ids)
    avg = {k: a.reshape(n, 2).mean(axis=1) for k, a in acc.items()}
    comparisons = np.column_stack([avg["assigned"] - z for z in avg.values()])
    intervals = resample(task.ids, comparisons)
    rows = []
    for i, (name, z) in enumerate(avg.items()):
        row = {
            "comparator": name,
            "calls": calls(name),
            "accuracy_pct": 100 * z.mean(),
            "assigned_minus_pp": 100 * comparisons[:, i].mean(),
        }
        for kind, (lo, hi) in intervals.items():
            row[kind + "_low_pp"] = 100 * lo[i]
            row[kind + "_high_pp"] = 100 * hi[i]
        if name in raw:
            a, cap, ignore = paired_bound(primary, raw[name].reshape(n, 2))
            if not np.allclose(
                a * (2 * task.labels[:, 0] - 1), comparisons[:, i], atol=1e-12, rtol=0
            ):
                raise ArithmeticError("Pairing check failed")
            row["paired_cap_pp"] = 100 * cap
            row["unpaired_cap_pp"] = 100 * ignore
        else:
            row.update(paired_cap_pp="", unpaired_cap_pp="")
        rows.append(row)
    singles = np.stack([raw[x] for x in MEMBERS], axis=1).reshape(n, 2, 3)
    envelope = best_member_bound(primary, singles)
    truth_gap = avg["assigned"].mean() - max(avg[m].mean() for m in MEMBERS)
    if truth_gap > envelope["exact"] + 1e-9:
        raise ArithmeticError("The observed gain exceeds a feasible-label maximum")
    eq = {
        "against_best_pp": 100 * truth_gap,
        **{k + "_pp": 100 * envelope[k] for k in ("nearest", "relaxed", "exact")},
        **{
            k + "_weight": float(p)
            for k, p in zip(MEMBERS, envelope["mixture"], strict=True)
        },
    }
    return rows, eq


def analyze(work, split, out):
    tasks, checks, specs = load(work, split)
    fit_path = work / "fit.json"
    if split == "pilot":
        fit = gate(tasks)
        fit["pilot"] = specs
    else:
        fit = json.loads(fit_path.read_bytes())
        if not fit["pass"] or fit["pilot"] != {
            m: digest(work / "inference" / "pilot" / m / "scores.jsonl")
            for m in MEMBERS
        }:
            raise RuntimeError("Pilot check failed")
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "performance.csv", checks)
    rows = []
    cells = []
    switches = []
    bounds = []
    for task_name, task in tasks.items():
        results, env = summarize(task, fit)
        rows.extend({"task": task_name, **r} for r in results)
        bounds.append({"task": task_name, **env})
        cells.extend({"task": task_name, **r} for r in breakdown(task, fit))
        switches.extend({"task": task_name, **r} for r in switch_cost(task, fit))
    for name, values in [
        ("comparisons", rows),
        ("cells", cells),
        ("bounds", bounds),
        ("switches", switches),
    ]:
        write_table(out / f"{name}.csv", values)
    if split == "pilot":
        native = gate({k: tasks[k + "_native"] for k in ("net", "copy")})
        record(out / "native.json", native)
        record(out / "fit.json", fit)
        record(fit_path, fit)
    print(split, fit["gates"])
    print("Assessment eligible", fit["pass"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("split", choices=("pilot", "assessment"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    analyze(args.work, args.split, args.out)


if __name__ == "__main__":
    main()
