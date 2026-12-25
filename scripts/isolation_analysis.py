"""Paper-paired comparisons of evidence selection and judgment on the same claims."""

import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import audit_isolation
import centered_analysis as first
import centered_worker as worker
import crossover_io as io
import numpy as np
from centered_inputs import parse_copy
from isolation_inputs import ARMS, key, original, requests

from fluoroscope.reviewer.data import jsonl

PIN = "94676c56ebb1cc29a457a85f7567d8778b389bafc13fe78347c40fd6e941e848"
DISPATCH = "42f24d5df011779db051ee0f2601b82eb196b61c9f4c221095085d74ccdd5efc"
RECEIPT = "adafeb97ffd1167fc05cd383ef63b87b20cfbb12ee498c09081373b7f25177f5"
CONTRASTS = (
    ("focus", "full"),
    ("only", "full"),
    ("implied", "full"),
    ("only", "focus"),
    ("implied", "named"),
)


def panel(rows, arm, preds, old):
    """Map the two arms with reused answers back to all eight decisions per paper."""
    groups = defaultdict(list)
    categories = Counter()
    for row in rows:
        if arm in ("implied", "named"):
            response = (
                preds[key(row, arm)] if arm == "implied" else old[first.copy_key(row)]
            )
            verdict = first.copy_value(response, row)
            categories[first.identify(parse_copy(response["text"]), row)] += 1
        else:
            verdict = first.direct_value(preds[key(row, arm)])
        groups[row["variant"]].append(verdict)
    arrays = {
        k: np.array(v).reshape(-1, 1 if k in ("lose", "win") else 2)
        for k, v in groups.items()
    }
    false, edit, reverse = arrays["false"], arrays["edit"], arrays["reverse"]
    agreement = np.column_stack((arrays["lose"] == 0, arrays["win"] == 1))
    decisions = np.column_stack(list(arrays.values()))
    exact = categories["correct"] if categories else None
    counts = {
        "early_false_yes": int((false[:, 0] == 1).sum()),
        "late_false_yes": int((false[:, 1] == 1).sum()),
        "edit_yes": int((edit == 1).sum()),
        "reverse_yes": int((reverse == 1).sum()),
        "decisive_correct": int(((false == 0) & (edit == 1)).sum()),
        "agreement_correct": int(agreement.sum()),
        "invalid": int((decisions < 0).sum()),
        "exact": exact,
        "n": len(false),
        **{
            k: categories[k] if categories else None
            for k in ("distractor", "reversed", "tie", "other", "unparseable")
        },
    }
    outcomes = {
        "decisive": ((false == 0) & (edit == 1)).mean(1),
        "early": (false[:, 0] == 1).astype(float),
        "late": (false[:, 1] == 1).astype(float),
        "edited_true": (edit == 1).mean(1),
        "reversed_true": (reverse == 1).mean(1),
        "coverage": (decisions >= 0).mean(1),
        "agreement": agreement.mean(1),
    }
    return counts, outcomes


def repetition(rows, preds, old):
    matched = [(preds[key(r, "full")], old[r["request_id"]]) for r in rows]
    gap = [
        abs((a["logp_yes"] - a["logp_no"]) - (b["logp_yes"] - b["logp_no"]))
        for a, b in matched
    ]
    return {
        "n": len(rows),
        "changed": sum(a["verdict"] != b["verdict"] for a, b in matched),
        "max_abs_margin_change": max(gap),
        "mean_abs_margin_change": np.mean(gap),
    }


def ordering(rows, preds, old, arm, draws):
    """Match identical claims with the claimant in the first and second row."""
    pairs = {}
    ambiguous = reversed_distractor = 0
    for row in rows:
        match = (row["paper"], row["variant"], row["order"])
        by_row = pairs.setdefault(match, {})
        response = (
            preds[key(row, "implied")] if arm == "implied" else old[first.copy_key(row)]
        )
        parsed = parse_copy(response["text"])
        label = first.identify(parsed, row)
        if label == "reversed":
            methods = [s.split(" | ") for s in row["prompt"].splitlines()[2:4]]
            other = [tuple(Decimal(m[j]) for m in methods) for j in [1, 3]]
            reversed_distractor += int(parsed in other)
            ambiguous += int(parsed[::-1] in other)
        by_row[row["claim_row"]] = (label, row["prompt"].splitlines()[4], row["gold"])
    cells = []
    for (label1, claim1, gold1), (label2, claim2, gold2) in (
        (p[0], p[1]) for p in pairs.values()
    ):
        if claim1 != claim2 or gold1 != gold2[::-1]:
            raise ValueError("Mismatched row-order comparison")
        cells.append([label1, label2])
    data = np.array(cells).reshape(draws.shape[1], 8, 2)
    out = {
        "arm": arm,
        "pairs": len(cells),
        "reversal_also_outer": reversed_distractor,
        "reversal_also_flipped_outer": ambiguous,
    }
    for name in ("correct", "reversed"):
        hits = data == name
        diff = hits[:, :, 1].mean(1) - hits[:, :, 0].mean(1)
        lo, hi = first.interval(diff, draws)
        out.update(
            {
                name + "_first": int(hits[:, :, 0].sum()),
                name + "_second": int(hits[:, :, 1].sum()),
                name + "_delta": diff.mean(),
                name + "_lo": lo,
                name + "_hi": hi,
            }
        )
    out["correct_to_reversed"] = int(
        ((data[:, :, 0] == "correct") & (data[:, :, 1] == "reversed")).sum()
    )
    out["reversed_to_correct"] = int(
        ((data[:, :, 0] == "reversed") & (data[:, :, 1] == "correct")).sum()
    )
    return out


def verify(folder, plan):
    receipt = io.read(folder / "gpu/complete.json")
    files = io.inventory(folder / "gpu")
    if files.pop("complete.json") != RECEIPT:
        raise ValueError("Wrong GPU receipt")
    old = first.DOC / "observations/gpu"
    if (
        receipt != {"plan": PIN, "files": files}
        or io.sha(folder / "dispatch.json") != DISPATCH
        or io.sha(old / "complete.json") != first.GPU_RECEIPT
        or plan["models"] != io.read(first.DOC / "observations/plan.json")["models"]
    ):
        raise ValueError("Wrong run or models")
    for f, digest in io.read(old / "complete.json")["files"].items():
        if io.sha(old / f) != digest:
            raise ValueError("Changed original observation")


def analyse(folder, out):
    path = first.DOC / "cases.json"
    plan = worker.checked((folder / "plan.json").read_bytes(), PIN, path.read_bytes())
    verify(folder, plan)
    cases = io.read(path)
    rows = original(cases)
    fresh = requests(cases)
    raw = jsonl(fresh)
    if sha256(raw).hexdigest() != plan["inputs"]["requests.jsonl"]:
        raise ValueError("Panel changed")
    paths = {m: folder / f"gpu/{m}.jsonl" for m in worker.layout.ORDER}
    with TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "requests.jsonl"
        manifest.write_bytes(raw)
        audit = audit_isolation.audit(manifest, paths.values())
    tables = defaultdict(list)
    draws = np.random.default_rng(1105).integers(len(cases), size=(10000, len(cases)))
    for model, src in paths.items():
        records = first.read_rows(src)
        worker.validate(model, fresh, records)
        pred = {r["request_id"]: r for r in records}
        old = {
            r["request_id"]: r
            for r in first.read_rows(first.DOC / f"observations/gpu/{model}.jsonl")
        }
        for arm in ("implied", "named"):
            tables["ordering"].append(
                {"model": model, **ordering(rows, pred, old, arm, draws)}
            )
        for mode in ("main", "mirror"):
            part = [r for r in rows if r["mode"] == mode]
            info = {"model": model, "mode": mode}
            tables["repeat"].append({**info, **repetition(part, pred, old)})
            scores = {}
            for arm in (*ARMS, "named"):
                counts, scores[arm] = panel(part, arm, pred, old)
                if arm != "named":
                    ref = audit["models"][model][mode][arm]
                    if any(counts[k] != v for k, v in ref.items()):
                        raise ValueError(
                            f"Independent audit mismatch {model}/{mode}/{arm}"
                        )
                tables["measurements"].append({**info, "arm": arm, **counts})
            for arm, base in CONTRASTS:
                for metric, v in scores[arm].items():
                    diff = v - scores[base][metric]
                    lo, hi = first.interval(diff, draws)
                    tables["effects"].append(
                        {
                            **info,
                            "arm": arm,
                            "reference": base,
                            "metric": metric,
                            "difference": diff.mean(),
                            "lo": lo,
                            "hi": hi,
                        }
                    )
        for arm in ARMS:
            keys = [r["request_id"] for r in fresh if r["arm"] == arm]
            if arm == "implied":
                continue
            ties = sum(pred[k]["logp_yes"] == pred[k]["logp_no"] for k in keys)
            off = sum(
                pred[k]["top_token"] not in first.LAYOUTS[model].answers for k in keys
            )
            tables["choices"].append(
                {
                    "model": model,
                    "arm": arm,
                    "n": len(keys),
                    "ties": ties,
                    "outside": off,
                }
            )
    out.mkdir(exist_ok=True, parents=True)
    for name, items in tables.items():
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(items[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
    print("Independent replay agrees for all new procedures and both row orders.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    analyse(args.folder, args.out)
