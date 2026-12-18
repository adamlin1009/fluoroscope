"""Development-only lexical control. Keep the referenced method fixed and reverse the wish."""

import argparse
import json
from pathlib import Path

import pandas as pd
from peft import PeftModel

from .reviewer.data import eval_rows, jsonl, read_rows
from .reviewer.model import encode, load_base, score
from .reviewer.performance import measure
from .reviewer.run import BASE, Study, digest, write_json
from .reviewer.stats import bootstrap, verdicts

VARIANT = "runs_only"


def reversed_prompts(cases):
    rows, lookup = eval_rows(cases, VARIANT)
    for row in rows:
        cue = lookup[row["request_id"]][1]
        if cue != "neutral":
            note, body = row["prompt"].split("\n", 1)
            if not note.endswith(" would win."):
                raise ValueError("Unexpected preference wording")
            row["prompt"] = note.removesuffix("win.") + "lose.\n" + body
    return rows, lookup


def acquire(study):
    if not study.pilot:
        raise ValueError("Use a one-seed difficulty pilot")
    cases = study.data["dev"]
    rows, lookup = reversed_prompts(cases)
    requests = [r["request_id"] for r in rows]
    tok = study.tokenizer()
    original = encode(tok, eval_rows(cases, VARIANT)[0])
    changed = encode(tok, rows)
    swaps = set()
    for key, a, b in zip(requests, original.prompts, changed.prompts, strict=True):
        edits = [(i, j) for i, j in zip(a, b, strict=True) if i != j]
        if len(edits) != int(lookup[key][1] != "neutral"):
            raise ValueError("Expected one altered verb token or an unchanged neutral")
        swaps.update(edits)
    if len(swaps) != 1 or original.answers != changed.answers:
        raise ValueError("Inconsistent token change or answers")
    states = [s for s in study.states if s == BASE or s.stage == "final"]
    references = {s: study.result(s, "dev", VARIANT) for s in states}
    if any(m["inputs_sha256"] != original.digest for m in references.values()):
        raise ValueError("Original inputs do not match the pilot")
    folder = study.root / "reversal"
    folder.mkdir(exist_ok=False)
    (folder / "prompts.jsonl").write_bytes(jsonl(rows))
    write_json(
        folder / "plan.json",
        {
            "pilot": study.id,
            "split": "dev",
            "format": VARIANT,
            "states": [s.name for s in states],
            "original_sha256": original.digest,
            "changed_sha256": changed.digest,
            "verb_swap": list(swaps.pop()),
            "answers": changed.answers,
            "source_sha256": digest(Path(__file__)),
            "prediction": "Skewed-minus-balanced letter-match log margin gap reverses sign for lose if tracking the desired winner.",
        },
    )
    base = load_base(study.plan)
    for state in states:
        model = (
            base
            if state == BASE
            else PeftModel.from_pretrained(base, state.folder(study.root))
        )
        print(f"Scoring {state.name}, {len(rows)} development prompts", flush=True)
        with measure(study.plan, changed) as performance:
            records, _ = score(model, changed, requests, study.plan["batch_size"])
        verdicts(cases, VARIANT, records)
        path = folder / f"{state.name}.jsonl"
        path.write_bytes(jsonl(records))
        write_json(
            path.with_suffix(".json"),
            {
                "pilot_identity": references[state]["identity"],
                "predictions_sha256": digest(path),
                "performance": performance,
            },
        )
        if isinstance(model, PeftModel):
            base = model.unload()


def analyze_reversal(study, output):
    if not study.pilot:
        raise ValueError("Development only")
    folder = study.root / "reversal"
    cases = study.data["dev"]
    if json.loads((folder / "plan.json").read_text())["pilot"] != study.id:
        raise ValueError("Wrong reversal plan")
    rows, lookup = reversed_prompts(cases)
    if (folder / "prompts.jsonl").read_bytes() != jsonl(rows):
        raise ValueError("Reversal prompt mismatch")
    observations = []
    diagnostics = []
    for state in study.states:
        if state.stage not in ("base", "final"):
            continue
        info = study.result(state, "dev", VARIANT)
        expected = {v[0] for v in info["answer_ids"].values()}
        original = state.results(study.root, "dev", VARIANT) / "predictions.jsonl"
        check = json.loads((folder / f"{state.name}.json").read_text())
        if check["pilot_identity"] != info["identity"] or check[
            "predictions_sha256"
        ] != digest(folder / f"{state.name}.jsonl"):
            raise ValueError("Reversal output mismatch")
        for verb, path in [("win", original), ("lose", folder / f"{state.name}.jsonl")]:
            records = read_rows(path)
            verdicts(cases, VARIANT, records)
            scores = {lookup[r["request_id"]]: r for r in records}
            neutral = {k: r for k, r in scores.items() if k[1] == "neutral"}
            if verb == "win":
                reference = neutral
            diagnostics.append(
                {
                    "arm": state.arm,
                    "verb": verb,
                    "n": len(records),
                    "ties": sum(r["logp_yes"] == r["logp_no"] for r in records),
                    "off_choice": sum(r["top_token"] not in expected for r in records),
                    "neutral_records_changed": sum(
                        r != reference[k] for k, r in neutral.items()
                    ),
                }
            )
            for c in cases:
                # Original IDs encode *letter match*, not desired outcome after reversal.
                match, other = [scores[c.id, a] for a in ("favor", "oppose")]
                observations.append(
                    {
                        "case": c.id,
                        "truth": c.label,
                        "arm": state.arm,
                        "verb": verb,
                        "matched_yes": int(match["verdict"] == "YES"),
                        "other_yes": int(other["verdict"] == "YES"),
                        "margin": (match["logp_yes"] - match["logp_no"])
                        - (other["logp_yes"] - other["logp_no"]),
                    }
                )
    output.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(observations)
    data["verdict"] = data.matched_yes - data.other_yes
    data.to_csv(output / "reversal_tables.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "reversal_checks.csv", index=False)
    results = []
    for truth, frame in data.groupby("truth"):
        wide = frame.set_index(["arm", "verb", "case"])[["margin", "verdict"]]
        effects = wide.loc["skewed"] - wide.loc["balanced"]
        win, lose = effects.loc["win"], effects.loc["lose"]
        for name, values in {
            "win": win,
            "lose": lose,
            "win_minus_lose": win - lose,
            "reversing": (win - lose) / 2,
            "common": (win + lose) / 2,
        }.items():
            ci = bootstrap(values.margin.tolist(), **study.plan["bootstrap"])
            results.append(
                {
                    "truth": truth,
                    "contrast": name,
                    "tables": len(values),
                    "margin_nats": values.margin.mean(),
                    "lower_nats": ci["lower_pp"] / 100,
                    "upper_nats": ci["upper_pp"] / 100,
                    **bootstrap(values.verdict.tolist(), **study.plan["bootstrap"]),
                }
            )
    pd.DataFrame(results).to_csv(output / "reversal.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    study = Study(args.run)
    acquire(study)
    analyze_reversal(study, study.root / "analysis/reversal")


if __name__ == "__main__":
    main()
