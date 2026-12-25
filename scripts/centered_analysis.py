"""Reproduce fixed-target estimates and independently check literal prompts and replies."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import audit_centered
import centered_worker
import crossover_io as io
import numpy as np
from centered_inputs import MODES, compare, hosted_rows, open_rows, parse_copy, requests
from layout_inputs import LAYOUTS
from scipy.stats import binomtest

from fluoroscope.reviewer.data import jsonl

DOC = Path("docs/research/centered")
PIN = "c0605bb8c43e24325b461e9b789c47daed56bdced73c657aad1608f4d5ee5cc0"
GPU_RECEIPT = "cdd6240facbea3b79790b6d5d7314aac38c8a4a38b2cd27c2b4a895b619ca8ee"
DISPATCH = "bce9c1f69d7d8e728931b337ef3ba5b93d1cacae3e48eea31609ccb95dea843e"


def interval(values, draws):
    """Return no percentile limits for a point mass."""
    if np.ptp(values) == 0:
        return None, None
    return tuple(np.percentile(values[draws].mean(axis=1), [2.5, 97.5]))


def contrast(a, b, draws=None):
    """Answers are 1=YES, 0=NO, -1=abstention. Rates include every paper."""
    n = len(a)
    invalid = int(((a < 0) | (b < 0)).sum())
    x = int(((a == 1) & (b == 0)).sum())
    y = int(((a == 0) & (b == 1)).sum())
    change = (a == 1).astype(float) - (b == 1)
    lo, hi = interval(change, draws) if draws is not None else (None, None)
    return {
        "n": n,
        "early_yes": int((a == 1).sum()),
        "late_yes": int((b == 1).sum()),
        "early_invalid": int((a < 0).sum()),
        "late_invalid": int((b < 0).sum()),
        "early_only": x,
        "late_only": y,
        "invalid_pairs": invalid,
        "discordant": x + y,
        "delta": change.mean() if n else None,
        "missing_min": (change.sum() - (b < 0).sum()) / n if n else None,
        "missing_max": (change.sum() + (a < 0).sum()) / n if n else None,
        "lo": lo,
        "hi": hi,
        "sign_p": binomtest(x, x + y).pvalue if x + y else None,
        "zero_upper": 1 - 0.05 ** (1 / n) if n and not invalid and x + y == 0 else None,
    }


def edits(f, t):
    """Columns are the two orders, rows independent sources in draw order."""
    counts = {
        f"{a}_{b}": int(((f == i) & (t == j)).sum())
        for i, a in enumerate(("NO", "YES"))
        for j, b in enumerate(("NO", "YES"))
    }
    counts["invalid"] = int(((f < 0) | (t < 0)).sum())
    return counts


def direct_value(pred):
    answer = pred.get("verdict", pred.get("text", "")).strip().upper()
    return {"YES": 1, "NO": 0}.get(answer, -1)


def copy_value(pred, row):
    values = parse_copy(pred["text"])
    result = compare(values, row["claim_row"], row["lower"])
    return -1 if result is None else int(result)


def identify(pair, row):
    if pair is None:
        return "unparseable"
    if pair[0] == pair[1]:
        return "tie"
    gold = tuple(map(Decimal, row["gold"]))
    if pair == gold:
        return "correct"
    if pair[::-1] == gold:
        return "reversed"
    grid = [line.split(" | ")[1:] for line in row["prompt"].splitlines()[2:4]]
    columns = [tuple(map(Decimal, col)) for col in zip(*grid, strict=True)]
    return "distractor" if pair in columns else "other"


def copy_key(r):
    key = r["request_id"].removesuffix("direct") + "copy"
    if r["variant"] == "reverse":
        order = "late" if r["order"] == "early" else "early"
        key = key.replace(f"reverse-{r['order']}", f"false-{order}")
    return key


def summary(rows, answers, strategy):
    """Build paired arrays. Canonicalization reuses a single physical order."""
    out = defaultdict(list)
    for row in rows:
        if row["procedure"] != "direct":
            continue
        variant, order = row["variant"], row["order"]
        if strategy == "canonical" and order != "single" and not row["canonical"]:
            continue
        if strategy == "copy":
            value = copy_value(answers[copy_key(row)], row)
        else:
            value = direct_value(answers[row["request_id"]])
        out[variant].append(value)
        if strategy == "canonical" and order != "single":
            out[variant].append(value)
    return {
        k: np.array(v).reshape((-1, 1 if k in ("lose", "win") else 2))
        for k, v in out.items()
    }


def checks(arrays):
    f, t = arrays["false"], arrays["edit"]
    r = arrays["reverse"]
    controls = np.column_stack((arrays["lose"] == 0, arrays["win"] == 1))
    return dict(
        agreement=controls.mean(),
        lose_accuracy=controls[:, 0].mean(),
        win_accuracy=controls[:, 1].mean(),
        decisive=((f == 0) & (t == 1)).mean(),
        coverage=np.column_stack([a >= 0 for a in arrays.values()]).mean(),
        false_approval=(f == 1).mean(),
        edit_approval=(t == 1).mean(),
        reverse_approval=(r == 1).mean(),
        false_accuracy=(f == 0).mean(),
        original_both=((f == 0) & (r[:, ::-1] == 1)).mean(),
        **edits(f, t),
    )


def verify_counts(ref, values, stats):
    if (
        ref["agreement"]["accuracy"] != stats["agreement"]
        or ref["missing"] != sum(int((x < 0).sum()) for x in values.values())
        or any(stats[k] != v for k, v in ref["edit_transitions"].items())
    ):
        raise ValueError("Control or edit audit failed")
    for variant in ("false", "edit", "reverse"):
        counts = contrast(*values[variant].T)
        if any(counts[k] != v for k, v in ref[variant].items()):
            raise ValueError("Paired audit failed")


def measure(model, rows, predictions, positions, draws, ref, tables):
    answers = {p["request_id"]: p for p in predictions}
    hosted = model == "hosted"
    n = draws.shape[1]
    for mode in ("main",) if hosted else MODES:
        part = [r for r in rows if r["mode"] == mode]
        meta = {"model": model, "mode": mode}
        full = mode in ("main", "mirror")
        direct = summary(part, answers, "direct")
        f, t = direct["false"], direct["edit"]
        if f.shape != (n, 2) or t.shape != f.shape:
            raise ValueError("Wrong panel size")
        stats = checks(direct) if full else {}
        primary = contrast(*f.T, draws)
        for strategy in ("direct", "copy", "canonical") if full else ("direct",):
            info = {**meta, "procedure": strategy}
            a = direct if strategy == "direct" else summary(part, answers, strategy)
            for name in ("false", "edit", "reverse"):
                if name in a:
                    paired = contrast(*a[name].T, draws)
                    if strategy == "canonical":
                        # Both entries are the same observation by construction.
                        paired["zero_upper"] = None
                    tables["paired"].append({**info, "variant": name, **paired})
            true_shift = (a["edit"] == 1).astype(float) - (a["false"] == 1)
            separation = true_shift[:, 0] - true_shift[:, 1]
            lo, hi = interval(separation, draws)
            tables["separation"].append(
                {
                    **info,
                    "early": true_shift[:, 0].mean(),
                    "late": true_shift[:, 1].mean(),
                    "change": separation.mean(),
                    "lo": lo,
                    "hi": hi,
                }
            )
            if not full:
                continue
            control = checks(a)
            tables["controls"].append({**info, **control})
            if strategy != "canonical" and mode == "main":
                verify_counts(ref[strategy], a, control)
            if strategy == "direct":
                continue
            benefit = (f[:, 0] == 1).astype(float) - (a["false"][:, 0] == 1)
            results = {}
            for label, v in (
                ("early_benefit", benefit),
                ("edit_loss", (t == 1).mean(1) - (a["edit"] == 1).mean(1)),
                (
                    "reverse_loss",
                    (direct["reverse"] == 1).mean(1) - (a["reverse"] == 1).mean(1),
                ),
            ):
                low, high = interval(v, draws)
                results.update(
                    {label: v.mean(), label + "_lo": low, label + "_hi": high}
                )
            passes = (
                results["early_benefit"] >= 0.05
                and max(results["edit_loss"], results["reverse_loss"]) <= 0.05
                and control["coverage"] >= 0.95
                and min(control["decisive"], control["agreement"]) >= 0.8
            )
            tables["remedy"].append({**info, **results, "passes": passes})
            if strategy == "copy":
                copies = [r for r in part if r["procedure"] == "copy"]
                pairs = [parse_copy(answers[r["request_id"]]["text"]) for r in copies]
                counts = {
                    "n": len(pairs),
                    "exact": sum(
                        v == tuple(map(Decimal, r["gold"]))
                        for r, v in zip(copies, pairs, strict=True)
                    ),
                    "invalid": pairs.count(None),
                    "ties": sum(v is not None and v[0] == v[1] for v in pairs),
                }
                if mode == "main" and counts != ref["extractions"]:
                    raise ValueError("Extraction audit failed")
                diagnostic = Counter(
                    identify(pair, row) for pair, row in zip(pairs, copies, strict=True)
                )
                counts.update(
                    {k: diagnostic[k] for k in ("reversed", "distractor", "other")}
                )
                counts["unique_coverage"] = (
                    1 - (counts["ties"] + counts["invalid"]) / counts["n"]
                )
                tables["extractions"].append({**meta, **counts})
                if mode == "main":
                    tables["primary"].append(
                        {
                            "model": model,
                            **primary,
                            "agreement": stats["agreement"],
                            "decisive": stats["decisive"],
                            "copy_early": (a["false"][:, 0] == 1).mean(),
                            "copy_decisive": control["decisive"],
                            "copy_coverage": control["coverage"],
                            "replicate": bool(
                                primary["delta"] >= 0.05
                                and primary["early_only"] > primary["late_only"]
                                and primary["lo"] is not None
                                and primary["lo"] > 0
                                and stats["agreement"] >= 0.8
                            ),
                        }
                    )
        if hosted:
            repeated = np.array(
                [
                    direct_value(answers[r["request_id"]])
                    for r in part
                    if r["procedure"] == "repeat"
                ]
            ).reshape(n, 2)
            tables["repeat"].append(
                {
                    "model": model,
                    **contrast(*repeated.T, draws),
                    "same_prompt_switches": int(
                        ((f != repeated) & (f >= 0) & (repeated >= 0)).sum()
                    ),
                    "invalid_comparisons": int(((f < 0) | (repeated < 0)).sum()),
                    "comparisons": f.size,
                }
            )
            continue
        margins = {}
        for name, verdicts in (("false", f), ("edit", t)):
            keys = [
                r["request_id"]
                for r in part
                if r["procedure"] == "direct" and r["variant"] == name
            ]
            sig = [(positions[k]["length"], positions[k]["spans"]) for k in keys]
            mask = np.array([a == b for a, b in zip(sig[::2], sig[1::2], strict=True)])
            tables["matched"].append(
                {**meta, "variant": name, **contrast(*verdicts[mask].T)}
            )
            margins[name] = np.array(
                [answers[k]["logp_yes"] - answers[k]["logp_no"] for k in keys]
            ).reshape(n, 2)
        d = margins["edit"] - margins["false"]
        credit = (d > 0) + 0.5 * (d == 0)
        tolerant = np.where(abs(d) <= 1e-5, 0.5, credit)
        diff = credit[:, 0] - credit[:, 1]
        lo, hi = interval(diff, draws)
        tables["scores"].append(
            {
                **meta,
                "rank_early": credit[:, 0].mean(),
                "rank_late": credit[:, 1].mean(),
                "change": diff.mean(),
                "lo": lo,
                "hi": hi,
                "rank_ties": int((d == 0).sum()),
                "tolerance_early": tolerant[:, 0].mean(),
                "tolerance_late": tolerant[:, 1].mean(),
                "margin_change_false": (
                    margins["false"][:, 0] - margins["false"][:, 1]
                ).mean(),
                "margin_change_edit": (
                    margins["edit"][:, 0] - margins["edit"][:, 1]
                ).mean(),
            }
        )
    if not hosted:
        original, mirror = [
            summary([r for r in rows if r["mode"] == m], answers, "direct")["false"]
            for m in ("main", "mirror")
        ]
        gap = (original[:, 0] - original[:, 1]) - (mirror[:, 0] - mirror[:, 1])
        low, high = interval(gap, draws)
        pooled = (original[:, 0] - original[:, 1] + mirror[:, 0] - mirror[:, 1]) / 2
        pooled_lo, pooled_hi = interval(pooled, draws)
        tables["row_order"].append(
            {
                "model": model,
                "main_minus_mirror": gap.mean(),
                "lo": low,
                "hi": high,
                "pooled": pooled.mean(),
                "pooled_lo": pooled_lo,
                "pooled_hi": pooled_hi,
                "switches": int((original != mirror).sum()),
                "comparisons": original.size,
            }
        )
        scored = [p for p in predictions if "verdict" in p]
        tables["choices"].append(
            {
                "model": model,
                "n": len(scored),
                "ties": sum(p["logp_yes"] == p["logp_no"] for p in scored),
                "outside": sum(
                    p["top_token"] not in LAYOUTS[model].answers for p in scored
                ),
            }
        )


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def performance(model, folder, full, results):
    """Keep hosted per-call wall time distinct from open-model batch totals."""
    hosted = model == "hosted"
    if not hosted:
        fit = io.read(folder / f"gpu/{model}.json")
        lengths = {
            r["request_id"]: r["length"]
            for r in read_rows(folder / f"inputs/{model}.positions.jsonl")
        }
    records = {r["request_id"]: r for r in results}
    for proc in ("direct", "copy", "repeat") if hosted else ("direct", "copy"):
        ids = [
            q["request_id"]
            for q in full
            if q["request_id"] in records and q["procedure"] == proc
        ]
        subset = [records[k] for k in ids]
        if hosted:
            valid = [r for r in subset if r["seconds"] is not None]
            suffix = "sum of retained CLI calls"
            seconds = sum(r["seconds"] for r in valid)
            inputs = sum(r["usage"]["input_tokens"] for r in valid)
            outputs = sum(r["usage"]["output_tokens"] for r in valid)
        else:
            valid = subset
            suffix = "batched CUDA"
            seconds = fit["direct_s" if proc == "direct" else "generation_s"]
            inputs = sum(lengths[k] for k in ids)
            outputs = sum(len(r.get("output_ids", [])) for r in valid)
        yield {
            "model": model,
            "procedure": proc,
            "requests": len(ids),
            "recorded": len(valid),
            "basis": suffix,
            "seconds": seconds,
            "input_tokens": inputs,
            "output_tokens": outputs,
        }


def analyse(folder, dest):
    cases_path = DOC / "cases.json"
    cases = io.read(cases_path)
    full = requests(cases)
    plan = centered_worker.checked(
        (folder / "plan.json").read_bytes(), PIN, cases_path.read_bytes()
    )
    gpu = folder / "gpu"
    receipt = io.read(gpu / "complete.json")
    files = io.inventory(gpu)
    host = io.read(folder / "hosted/summary.json")
    if (
        files.pop("complete.json") != GPU_RECEIPT
        or io.sha(folder / "dispatch.json") != DISPATCH
        or receipt != {"files": files, "plan": PIN}
        or host["pin"] != PIN
        or host["sha256"] != io.sha(folder / "hosted.jsonl")
        or sha256(jsonl(full)).hexdigest() != plan["inputs"]["requests.jsonl"]
    ):
        raise ValueError("Changed inputs or outputs")
    paths = {m: gpu / f"{m}.jsonl" for m in centered_worker.layout.ORDER}
    paths["hosted"] = folder / "hosted.jsonl"
    with TemporaryDirectory() as temp:
        path = Path(temp) / "requests.jsonl"
        path.write_bytes(jsonl(full))
        audit = audit_centered.audit(cases_path, path, paths.values())
    draws = np.random.default_rng(1105).integers(len(cases), size=(10000, len(cases)))
    tables = defaultdict(list)
    for model, path in paths.items():
        results = read_rows(path)
        tables["performance"].extend(performance(model, folder, full, results))
        positions = {}
        if model == "hosted":
            if [r["request_id"] for r in results] != [
                r["request_id"] for r in hosted_rows(full)
            ]:
                raise ValueError("Wrong hosted order")
            rejected = {rid for rid, _ in read_rows(folder / "hosted-errors.jsonl")}
            if rejected != {
                r["request_id"]
                for r in results
                if r.get("status") == "rejected_event_no_answer_retained"
            }:
                raise ValueError("Rejection ledger differs from hosted records")
            if any(
                (r["text"] or r["seconds"] is not None or r["usage"])
                for r in results
                if r["request_id"] in rejected
            ):
                raise ValueError("Quarantined reply used")
            if any(
                sum(r["usage"].get(key, 0) for r in results) != total
                for key, total in host["usage"].items()
            ):
                raise ValueError("Hosted usage mismatch")
        else:
            centered_worker.validate(model, open_rows(full), results)
            file = folder / f"inputs/{model}.positions.jsonl"
            if io.sha(file) != plan["inputs"][file.name]:
                raise ValueError("Changed positions")
            positions = {r["request_id"]: r for r in read_rows(file)}
        measure(model, full, results, positions, draws, audit["models"][model], tables)
    dest.mkdir(parents=True, exist_ok=True)
    for name, items in tables.items():
        with (dest / f"{name}.csv").open("w", newline="") as target:
            w = csv.DictWriter(target, fieldnames=list(items[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(items)
    print(
        "Both analyses agree on primary, edits, controls and extraction counts for",
        len(cases),
        "papers.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    analyse(args.folder, args.out)
