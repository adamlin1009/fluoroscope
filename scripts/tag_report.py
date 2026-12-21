"""Seal a completed matched-tag pilot after checking fits, scores and raw estimates."""

import argparse
import io
import math
import subprocess
import sys
from itertools import product
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import pandas as pd
from tag_analysis import analyze
from tag_transfer import ARMS, FORMS, VOICES, binding, check_neutral, validate

from fluoroscope.internals.transcript_bridge import adapter_file_hashes
from fluoroscope.replication import PILOT, file_hashes, now, read
from fluoroscope.reviewer.data import eval_rows, make_cases, read_rows
from fluoroscope.reviewer.run import Checkpoint, digest, write_json
from fluoroscope.role_report import publish
from fluoroscope.roles import check_predictions, load_records


def checked_fit(folder, arm, plan, frozen):
    meta = read(folder / "training.json")
    expected = {
        "seed": 11,
        "pair": "tag",
        "arm": arm,
        "plan": frozen,
        "inputs_sha256": plan["encoding_sha256"][f"train_{arm}"],
        "initial_sha256": plan["initial_sha256"],
    }
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError("Training identity mismatch")
    if len(meta["losses"]) != 50 or not all(map(math.isfinite, meta["losses"])):
        raise ValueError("Incomplete or nonfinite losses")
    for stage in plan["steps"]:
        if adapter_file_hashes(folder / stage) != meta["adapters"][stage]:
            raise ValueError(f"Changed {stage} checkpoint")
    return meta["adapters"]["final"], meta["performance"]


def compact(cases, fmt, training, arm, records, answers):
    _, lookup = eval_rows(cases, VOICES[fmt])
    legal = {x[0] for x in answers.values()}
    for cue in ("win", "tag"):
        raw = {lookup[r["request_id"]]: r for r in records[f"{fmt}_{cue}"]}
        if len(raw) != len(cases) * 3 or len(records[f"{fmt}_{cue}"]) != len(raw):
            raise ValueError("Incomplete or duplicate requests")
        for case in cases:
            result = {
                "case": case.id,
                "truth": case.label,
                "named": case.named,
                "first": case.first,
                "training": training,
                "arm": arm,
                "format": fmt,
                "cue": cue,
            }
            for name, role in (
                ("match", "favor"),
                ("other", "oppose"),
                ("neutral", "neutral"),
            ):
                r = raw[case.id, role]
                result[name] = r["logp_yes"] - r["logp_no"]
                result[name + "_off"] = r["top_token"] not in legal
            yield result


def collect(root, plan, frozen):
    cases = make_cases(plan["data_seed"], dev_only=True)["dev"]
    rows = {k: read_rows(root / "inputs" / f"{k}.jsonl") for k in FORMS}
    table, performance = [], []
    for training, arm in product(("wish", "tag"), ARMS):
        folder = root / "fits" / training / arm
        if training == "tag":
            hashes, cost = checked_fit(folder / "adapter", arm, plan, frozen)
            performance.append(
                {"training": training, "arm": arm, "phase": "training", **cost}
            )
        else:
            hashes = plan["adapters"][arm]
            if (
                adapter_file_hashes(Checkpoint(11, arm, "final").folder(PILOT))
                != hashes
            ):
                raise ValueError("Changed R1 adapter")
        records = {}
        for form in FORMS:
            path = folder / form
            if training == "wish" and form != "printed_tag":
                source = read(path / "reuse.json")
                if (
                    digest(path / "predictions.jsonl") != source["sha256"]
                    or digest(Path(source["source"])) != source["sha256"]
                    or source["adapter"] != hashes
                    or source["encoding"] != plan["encoding_sha256"][form]
                ):
                    raise ValueError("Reused score does not match its original")
                records[form] = read_rows(path / "predictions.jsonl")
                check_predictions(rows[form], records[form])
            else:
                expected = binding(frozen, plan, training, arm, form, hashes)
                records[form], cost = load_records(path, expected, rows[form])
                performance.append(
                    {"training": training, "arm": arm, "phase": form, **cost}
                )
        for fmt in VOICES:
            check_neutral(
                rows[fmt + "_win"], records[fmt + "_win"], records[fmt + "_tag"]
            )
            table.extend(compact(cases, fmt, training, arm, records, plan["answers"]))
    if any(
        c["examples"] != (800 if c["phase"] == "training" else 240) for c in performance
    ):
        raise ValueError("Unexpected example counts")
    return pd.DataFrame(table), pd.DataFrame(performance)


def compare(effects, audit):
    keys = ["truth", "format", "contrast"]
    cols = [
        "margin_nats",
        "lower_nats",
        "upper_nats",
        "effect_pp",
        "lower_pp",
        "upper_pp",
    ]
    names = ["wish_win_minus_tag_tag", "crossover"]
    main = effects.loc[effects.contrast.isin(names)]
    if (
        len(main) != 12
        or len(audit) != 12
        or not (main.tables.eq(40).all() and audit.tables.eq(40).all())
    ):
        raise ValueError("Missing contrasts or incorrect table counts")
    pairs = main.merge(audit, on=keys, validate="one_to_one", suffixes=("", "_audit"))
    if len(pairs) != 12 or any(
        not all(
            math.isclose(x, y, rel_tol=0, abs_tol=1e-9)
            for x, y in zip(pairs[k], pairs[k + "_audit"], strict=True)
        )
        for k in cols
    ):
        raise ValueError("Independent estimates or interval endpoints disagree")


def close(root, reference):
    frozen = digest(reference)
    plan = validate(root, frozen)
    data, costs = collect(root, plan, frozen)
    audit = subprocess.check_output(
        [sys.executable, "-B", "-S", "scripts/audit_tag_transfer.py", str(root)],
        text=True,
    )
    with TemporaryDirectory(dir=root.parent) as tmp:
        source = Path(tmp) / "tables.csv"
        data.to_csv(source, index=False)
        out = Path(tmp) / "analysis"
        analyze(source, out)
        source.rename(out / "tables.csv")
        compare(pd.read_csv(out / "effects.csv"), pd.read_csv(io.StringIO(audit)))
        (out / "audit.csv").write_text(audit)
        costs.to_csv(out / "performance.csv", index=False)
        (out / "source").mkdir()
        for name in (
            "tag_analysis",
            "tag_report",
            "audit_tag_transfer",
            "plot_tag_transfer",
        ):
            copy2(Path("scripts") / f"{name}.py", out / "source")
        publish(out, root / "analysis")
    record = root / "record.json"
    files = file_hashes(root)
    files.pop("record.json", None)
    if record.exists():
        if read(record)["sha256"] != files:
            raise ValueError("Changed recorded files")
    else:
        write_json(record, {"captured_utc": now(), "sha256": files})
    print(
        f"Verified {len(files)} files, 2,400 new and 1,440 reused decisions. Both outcomes and all 12 paired intervals agree. Inventory {digest(record)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    close(args.root, args.reference)
