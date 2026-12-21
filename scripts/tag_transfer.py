"""Seed-11 development pilot. Only the tag-trained pair requires new fits."""

import argparse
from pathlib import Path
from shutil import copy2
from tempfile import mkdtemp

from peft import PeftModel

from fluoroscope.comparison import watch_power
from fluoroscope.cue_transfer import NOTES, edits
from fluoroscope.internals.transcript_bridge import adapter_file_hashes
from fluoroscope.replication import (
    ARMS,
    PILOT,
    check_edits,
    file_hashes,
    fit,
    now,
    read,
    release,
)
from fluoroscope.research_record import verify
from fluoroscope.reviewer.data import eval_rows, jsonl, read_rows
from fluoroscope.reviewer.model import encode, load_base, score, tokenizer_for
from fluoroscope.reviewer.performance import measure
from fluoroscope.reviewer.run import Checkpoint, Study, digest, environment, write_json
from fluoroscope.roles import check_predictions, load_records

DOCS = Path("docs/research")
CUES = Path("artifacts/reviewer/qwen3-8b-cues-11")
VOICES = {"printed": "author", "hidden": "runs_only"}
NOTES_BY_LINE = {
    f"Before the runs, I hoped method {letter} would win.": f"Before the runs, {NOTES['tag'].format(letter)}"
    for letter in "AB"
}
NEUTRAL = "Before the runs, I had no preference between the methods."
FORMS = tuple(f"{fmt}_{cue}" for fmt in VOICES for cue in ("win", "tag"))


def replace_note(row):
    note, body = row["prompt"].split("\n", 1)
    if note == NEUTRAL and "completion" not in row:
        return row.copy()
    if note not in NOTES_BY_LINE:
        raise ValueError("Unexpected cue or neutral training row")
    return dict(row, prompt=NOTES_BY_LINE[note] + "\n" + body)


def check_tokens(wish, tag, rows, expected):
    if wish.answers != tag.answers:
        raise ValueError("Answer tokens changed")
    for a, b, row in zip(wish.prompts, tag.prompts, rows, strict=True):
        target = [] if row["prompt"].startswith(NEUTRAL + "\n") else expected
        if [list(d) for d in edits(a, b)] != target:
            raise ValueError("Cue edits changed length, method position or evidence")


def parents():
    for path, folder in ((PILOT, "pilot"), (CUES, "cues")):
        for filename in ("plan.json", "record.json"):
            if digest(path / filename) != digest(DOCS / folder / filename):
                raise ValueError("Unexpected development archive")
    if not read(PILOT / "plan.json").get("difficulty_pilot"):
        raise ValueError("Requires the development-only R1 pilot")
    verify(PILOT)
    reference = read(CUES / "plan.json")
    if reference["pilot_record_sha256"] != digest(PILOT / "record.json"):
        raise ValueError("R3 parent mismatch")
    for name, sha in read(CUES / "record.json")["sha256"].items():
        if name.startswith(str(CUES / "tag") + "/") and digest(Path(name)) != sha:
            raise ValueError("R3 tag archive changed")
    return Study(PILOT), reference


def prepare(root):
    if root.exists() or any(
        root.resolve().is_relative_to(d.resolve()) for d in (PILOT, CUES)
    ):
        raise ValueError("Use a separate new root")
    study, ref = parents()
    tok = study.tokenizer()
    plan = {
        k: study.plan[k]
        for k in (
            "model",
            "revision",
            "device",
            "dtype",
            "batch_size",
            "micro_batch",
            "effective_batch",
            "steps",
            "seeds",
            "data_seed",
            "lora",
            "adamw",
            "bootstrap",
        )
    }
    plan.update(
        study="tag-transfer",
        split="dev",
        prepared_utc=now(),
        environment=environment(),
        pilot_record=digest(PILOT / "record.json"),
        cues_record=digest(CUES / "record.json"),
        answers=ref["answers"],
        encoding_sha256={},
        adapters={},
        initial_sha256=None,
    )
    root.mkdir(parents=True, exist_ok=False)
    inputs = root / "inputs"
    inputs.mkdir()
    delta = ref["edits"]["from_win"]["tag"]
    all_rows = {}
    encoded = {}

    def save(name, rows, ids):
        if ids.answers != plan["answers"]:
            raise ValueError("Wrong answer IDs")
        (inputs / f"{name}.jsonl").write_bytes(jsonl(rows))
        (inputs / f"{name}.tokens.jsonl").write_bytes(
            jsonl([ids.answers, *ids.prompts])
        )
        plan["encoding_sha256"][name] = ids.digest
        all_rows[name], encoded[name] = rows, ids

    for arm in ARMS:
        state = Checkpoint(11, arm, "final")
        meta = study.training(state)
        plan["adapters"][arm] = meta["adapters"]["final"]
        if plan["initial_sha256"] not in (None, meta["initial_sha256"]):
            raise ValueError("Mismatched R1 initializations")
        plan["initial_sha256"] = meta["initial_sha256"]
        original = read_rows(PILOT / f"data/train_{arm}.jsonl")
        old = encode(tok, original)
        if old.digest != meta["inputs_sha256"] or len(original) != 800:
            raise ValueError("Changed pilot training inputs")
        new = [replace_note(r) for r in original]
        tag = encode(tok, new)
        check_tokens(old, tag, original, delta)
        save(f"train_{arm}", new, tag)
    changed = [
        a != b
        for a, b in zip(
            all_rows["train_balanced"], all_rows["train_skewed"], strict=True
        )
    ]
    if sum(changed) != 320:
        raise ValueError("Wrong number of letter edits")
    check_edits(
        encoded["train_balanced"],
        encoded["train_skewed"],
        changed,
        ref["edits"]["letter"],
    )
    for fmt, voice in VOICES.items():
        rows, _lookup = eval_rows(study.data["dev"], voice)
        tags = [replace_note(r) for r in rows]
        win, tag = encode(tok, rows), encode(tok, tags)
        if (
            len(rows) != 240
            or jsonl(rows) != (PILOT / f"data/dev_{voice}.jsonl").read_bytes()
        ):
            raise ValueError("Invalid development grid")
        check_tokens(win, tag, rows, delta)
        if fmt == "hidden" and (
            tag.digest != ref["inputs_sha256"]["tag"]
            or jsonl(tags) != (CUES / "tag/prompts.jsonl").read_bytes()
        ):
            raise ValueError("R3 tag inputs changed")
        save(fmt + "_win", rows, win)
        save(fmt + "_tag", tags, tag)
        for arm in ARMS:
            state = Checkpoint(11, arm, "final")
            info = study.result(state, "dev", voice)
            if info["inputs_sha256"] != win.digest:
                raise ValueError("Original scoring tokens changed")
            old = state.results(PILOT, "dev", voice) / "predictions.jsonl"
            reused = {fmt + "_win": old}
            if fmt == "hidden":
                archived = read(CUES / f"tag/{state.name}.json")
                src = CUES / f"tag/{state.name}.jsonl"
                if (
                    archived["pilot_identity"] != info["identity"]
                    or archived["plan_sha256"] != digest(CUES / "plan.json")
                    or archived["predictions_sha256"] != digest(src)
                ):
                    raise ValueError("R3 checkpoint or prediction mismatch")
                reused["hidden_tag"] = src
            for variant, path in reused.items():
                target = root / "fits/wish" / arm / variant
                target.mkdir(parents=True)
                check_predictions(all_rows[variant], read_rows(path))
                copy2(path, target / "predictions.jsonl")
                write_json(
                    target / "reuse.json",
                    {
                        "source": str(path),
                        "sha256": digest(path),
                        "adapter": plan["adapters"][arm],
                        "encoding": encoded[variant].digest,
                    },
                )
            if fmt == "hidden":
                check_neutral(rows, read_rows(old), read_rows(reused["hidden_tag"]))
    copy2(DOCS / "log.md", root / "preflight.md")
    for f in (
        Path("scripts/tag_transfer.py"),
        Path("scripts/hq_runner.py"),
        DOCS / "tag-transfer/protocol.md",
        Path("pyproject.toml"),
        Path("uv.lock"),
        *Path("src/fluoroscope").rglob("*.py"),
    ):
        dest = root / "source" / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy2(f, dest)
    plan["files"] = file_hashes(root)
    write_json(root / "plan.json", plan)
    print(
        "Prepared 1600 training rows, 960 development requests and six verified archived blocks."
    )
    print("Plan SHA-256", digest(root / "plan.json"))


def check_neutral(rows, a, b):
    count = 0
    for row, x, y in zip(rows, a, b, strict=True):
        if row["prompt"].startswith(NEUTRAL + "\n"):
            if x != y:
                raise ValueError("Neutral predictions changed")
            count += 1
    if count != 80:
        raise ValueError("Missing neutral controls")


def validate(root, frozen):
    if digest(root / "plan.json") != frozen:
        raise ValueError("Plan digest mismatch")
    plan = read(root / "plan.json")
    if (plan["study"], plan["split"], plan["seeds"], plan["data_seed"]) != (
        "tag-transfer",
        "dev",
        [11],
        1701,
    ):
        raise ValueError("Wrong study")
    if (
        environment() != plan["environment"]
        or digest(PILOT / "record.json") != plan["pilot_record"]
        or digest(CUES / "record.json") != plan["cues_record"]
    ):
        raise ValueError("Changed environment or parent")
    for name, sha in plan["files"].items():
        if digest(root / name) != sha or (
            name.startswith("source/")
            and digest(Path(name).relative_to("source")) != sha
        ):
            raise ValueError(f"Changed frozen file {name}")
    return plan


def binding(frozen, plan, training, arm, variant, adapter):
    return {
        "plan": frozen,
        "training": training,
        "arm": arm,
        "seed": 11,
        "variant": variant,
        "dev_sha256": plan["encoding_sha256"][variant],
        "adapter_sha256": adapter,
    }


def score_fit(root, frozen, plan, training, arm, checkpoint, hashes, rows, encoded):
    if adapter_file_hashes(checkpoint) != hashes:
        raise ValueError("Adapter changed before scoring")
    model = None
    records = {}
    for form in FORMS:
        folder = root / "fits" / training / arm / form
        if training == "wish" and form != "printed_tag":
            records[form] = read_rows(folder / "predictions.jsonl")
            check_predictions(rows[form], records[form])
            continue
        expected = binding(frozen, plan, training, arm, form, hashes)
        if not folder.exists():
            if model is None:
                model = PeftModel.from_pretrained(load_base(plan), checkpoint)
            print(now(), training, arm, "scoring", form, flush=True)
            ids = [r["request_id"] for r in rows[form]]
            with measure(plan, encoded[form]) as perf:
                raw, _ = score(model, encoded[form], ids, plan["batch_size"])
            check_predictions(rows[form], raw)
            temp = Path(mkdtemp(prefix=form + "-", dir=folder.parent))
            path = temp / "predictions.jsonl"
            path.write_bytes(jsonl(raw))
            write_json(
                temp / "summary.json",
                dict(
                    **expected,
                    performance=perf,
                    predictions_sha256=digest(path),
                    completed_utc=now(),
                ),
            )
            temp.rename(folder)
        records[form], cost = load_records(folder, expected, rows[form])
        print(now(), form, round(cost["seconds"], 2), "s", flush=True)
        if form.endswith("_tag"):
            check_neutral(
                rows[form], records[form.replace("_tag", "_win")], records[form]
            )
    if adapter_file_hashes(checkpoint) != hashes:
        raise ValueError("Adapter changed during scoring")


def run(root, frozen):
    plan = validate(root, frozen)
    if (root / "record.json").exists() or (root / "analysis").exists():
        raise ValueError("Already reported")
    tok = tokenizer_for(plan)
    rows, encoded = {}, {}
    for name, sha in plan["encoding_sha256"].items():
        rows[name] = read_rows(root / f"inputs/{name}.jsonl")
        encoded[name] = encode(tok, rows[name])
        if encoded[name].digest != sha or encoded[name].answers != plan["answers"]:
            raise ValueError(f"Input token drift in {name}")
    starts = {11: plan["initial_sha256"]}
    for i, arm in enumerate(ARMS):
        folder = root / "fits/tag" / arm
        folder.mkdir(exist_ok=True, parents=True)
        name = f"train_{arm}"
        identity = {
            "pair": "tag",
            "arm": arm,
            "seed": 11,
            "plan": frozen,
            "inputs_sha256": encoded[name].digest,
        }
        print(f"HQ_PROGRESS {i * 2}/6 Training {arm} tag", flush=True)
        meta = fit(
            folder,
            identity,
            plan,
            encoded[name],
            [r["completion"] for r in rows[name]],
            starts,
        )
        release()
        print(f"HQ_PROGRESS {i * 2 + 1}/6 Scoring {arm} tag", flush=True)
        score_fit(
            root,
            frozen,
            plan,
            "tag",
            arm,
            folder / "adapter/final",
            meta["adapters"]["final"],
            rows,
            encoded,
        )
        release()
    for i, arm in enumerate(ARMS):
        print(f"HQ_PROGRESS {i + 4}/6 Scoring printed tag on {arm} wish", flush=True)
        score_fit(
            root,
            frozen,
            plan,
            "wish",
            arm,
            Checkpoint(11, arm, "final").folder(PILOT),
            plan["adapters"][arm],
            rows,
            encoded,
        )
        release()
    validate(root, frozen)
    print("HQ_PROGRESS 6/6 Development acquisition complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("root", type=Path)
    launch = sub.add_parser("run")
    launch.add_argument("root", type=Path)
    launch.add_argument("--plan-sha256", required=True)
    args = cli.parse_args()
    if args.command == "prepare":
        prepare(args.root)
    else:
        with watch_power():
            run(args.root, args.plan_sha256)
