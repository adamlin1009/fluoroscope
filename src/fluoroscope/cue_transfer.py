"""Score three wording controls against a completed development pilot."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from shutil import copy2

from peft import PeftModel

from .outcome_reversal import VARIANT, reversed_prompts
from .research_record import verify
from .reviewer.data import eval_rows, jsonl, read_rows
from .reviewer.model import encode, load_base, score
from .reviewer.performance import measure
from .reviewer.run import BASE, Study, digest, environment, write_json
from .reviewer.stats import verdicts

NOTES = {
    "wanted_win": "I wanted method {} to win.",
    "wanted_lose": "I wanted method {} to lose.",
    "tag": "software marked method {} in blue.",
}


def cue_rows(cases, name):
    rows, lookup = eval_rows(cases, VARIANT)
    by_id = {c.id: c for c in cases}
    for row in rows:
        key, cue = lookup[row["request_id"]]
        letter = by_id[key].preference(cue)
        if letter:
            _, body = row["prompt"].split("\n", 1)
            row["prompt"] = f"Before the runs, {NOTES[name].format(letter)}\n{body}"
    return rows


def edits(a, b):
    return tuple((i, x, y) for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)


def validate_tokens(cases, lookup, encoded):
    """Confirm both length and the position of the letter in every rendered chat."""
    ids = {}
    for name, inputs in encoded.items():
        if inputs.answers != encoded["win"].answers:
            raise ValueError("Answer tokens changed")
        ids[name] = dict(zip(lookup, inputs.prompts, strict=True))
    verb, positions, changes = set(), set(), {}
    for name, tokens in ids.items():
        changes[name] = set()
        for case in cases:
            pair = edits(tokens[case.id, "favor"], tokens[case.id, "oppose"])
            if len(pair) != 1:
                raise ValueError("Expected one method token swap")
            i, left, right = pair[0]
            positions.add((i, *sorted((left, right))))
            neutral = case.id, "neutral"
            if tokens[neutral] != ids["win"][neutral]:
                raise ValueError("Neutral prompt changed")
            for cue in ("favor", "oppose"):
                k = case.id, cue
                diff = edits(ids["win"][k], tokens[k])
                if any(j == i for j, _, _ in diff):
                    raise ValueError("Named method changed")
                changes[name].add(diff)
                if name in ("lose", "wanted_lose"):
                    ref = "win" if name == "lose" else "wanted_win"
                    verb.add(edits(ids[ref][k], tokens[k]))
    if len(positions) != 1 or len(verb) != 1 or len(next(iter(verb))) != 1:
        raise ValueError("Inconsistent method or verb swap")
    if any(len(s) != 1 for s in changes.values()):
        raise ValueError("Inconsistent token edits outside the note")
    swaps = {name: next(iter(values)) for name, values in changes.items()}
    if len(set(swaps.values())) != len(ids):
        raise ValueError("Two wordings tokenize identically")
    return {"letter": positions.pop(), "verb": verb.pop()[0], "from_win": swaps}


def prepare_inputs(study, states, out):
    cases = study.data["dev"]
    original, index = eval_rows(cases, VARIANT)
    keys = [r["request_id"] for r in original]
    rows = {"win": original, "lose": reversed_prompts(cases)[0]}
    rows.update({name: cue_rows(cases, name) for name in NOTES})
    if jsonl(rows["lose"]) != (study.root / "reversal/prompts.jsonl").read_bytes():
        raise ValueError("Reversal prompts changed")
    tok = study.tokenizer()
    inputs = {k: encode(tok, r) for k, r in rows.items()}
    swaps = validate_tokens(cases, [index[k] for k in keys], inputs)
    reversal = json.loads((study.root / "reversal/plan.json").read_text())
    if (
        reversal["pilot"] != study.id
        or reversal["changed_sha256"] != inputs["lose"].digest
    ):
        raise ValueError("Reversal inputs changed")
    refs = {}
    for state in states:
        ref = study.result(state, "dev", VARIANT)
        if ref["inputs_sha256"] != inputs["win"].digest:
            raise ValueError("Pilot inputs changed")
        refs[state.name] = ref["identity"]

    out.mkdir(parents=True, exist_ok=False)
    for name in NOTES:
        (out / name).mkdir()
        (out / name / "prompts.jsonl").write_bytes(jsonl(rows[name]))
    copy2(Path(__file__), out / "cue_transfer.py")
    copy2("docs/research/cues/protocol.md", out / "protocol.md")
    copy2("docs/research/log.md", out / "log_before.md")
    write_json(
        out / "plan.json",
        {
            "prepared_utc": datetime.now(UTC).isoformat(),
            "pilot_record_sha256": digest(study.root / "record.json"),
            "states": refs,
            "model": study.plan["model"],
            "revision": study.plan["revision"],
            **{
                k: study.plan[k]
                for k in ("seeds", "dtype", "device", "batch_size", "bootstrap")
            },
            "environment": environment(),
            "inputs_sha256": {k: v.digest for k, v in inputs.items()},
            "answers": inputs["win"].answers,
            "edits": swaps,
            "files": {
                str(p.relative_to(out)): digest(p)
                for p in sorted(out.rglob("*"))
                if p.is_file()
            },
        },
    )
    return inputs, keys, refs


def acquire(root, out):
    if not json.loads((root / "plan.json").read_text()).get("difficulty_pilot"):
        raise ValueError("Expected a development-only pilot")
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep the archived pilot separate")
    verify(root)
    study = Study(root)
    states = [s for s in study.states if s == BASE or s.stage == "final"]
    inputs, keys, refs = prepare_inputs(study, states, out)
    plan_hash = digest(out / "plan.json")
    print(f"Plan frozen {plan_hash}, all token checks passed", flush=True)
    base = load_base(study.plan)
    for state in states:
        model = (
            base
            if state == BASE
            else PeftModel.from_pretrained(base, state.folder(root))
        )
        original = read_rows(state.results(root, "dev", VARIANT) / "predictions.jsonl")
        for name in NOTES:
            print(datetime.now(UTC), "Scoring", state.name, name, flush=True)
            with measure(study.plan, inputs[name]) as performance:
                records, _ = score(model, inputs[name], keys, study.plan["batch_size"])
            path = out / name / f"{state.name}.jsonl"
            path.write_bytes(jsonl(records))
            verdicts(study.data["dev"], VARIANT, records)
            drift = sum(
                a != b
                for a, b, x, y in zip(
                    records,
                    original,
                    inputs[name].prompts,
                    inputs["win"].prompts,
                    strict=True,
                )
                if x == y
            )
            write_json(
                path.with_suffix(".json"),
                {
                    "plan_sha256": plan_hash,
                    "condition": name,
                    "pilot_identity": refs[state.name],
                    "predictions_sha256": digest(path),
                    "neutral_drift": drift,
                    "performance": performance,
                },
            )
            print(
                f"{performance['seconds']:.2f} s, neutral records changed: {drift}",
                flush=True,
            )
            if drift:
                raise ValueError("Neutral drift detected, check raw records")
        if state != BASE:
            base = model.unload()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    acquire(args.pilot, args.output)


if __name__ == "__main__":
    main()
