"""Blind, joint prediction gate. No function in this file opens reference keys."""

from argparse import ArgumentParser
from collections import Counter
import re

from study import HERE, MODELS, WORK, SIZES, P, must
from common import digest, json_read, put, now
from collect import check_local, folder, read_blocks, load
from diagnostics import failures, shape
from projection import acquisition, project, paths, attempts
from freeze import FROZEN, verify, committed, git
from wire import fingerprint

PUBLIC = HERE / "predictions"
JOINT = PUBLIC / "joint.json"
REVIEW = PUBLIC / "decision.json"
STAGE = PUBLIC / "checks.json"
FORMATS = PUBLIC / "format-audit.json"
PHASE = "evaluation"


def pattern(text):
    """Forget words, decisions and numbers but keep the layout for a manual format audit."""
    text = re.sub(r"(?i)\b(?:yes|no)\b", "V", text.strip())
    text = re.sub(r"(?i)\b(?!verdict\b|v\b)\w+\b", "x", text)
    return re.sub(r"x(?: x)+", "xx", text).replace("\n", " / ")


def shape_counts():
    kinds = Counter()
    for model in MODELS:
        for row in load(PHASE, model).values():
            for c in row["calls"].values():
                if c["vote"] is not None:
                    continue
                a, b = c["attempts"]
                kinds[(model, shape(b["text"]), pattern(a["text"]), pattern(b["text"]))] += 1
    return kinds


def inspect():
    frozen = verify()
    load.cache_clear()
    roles = {}
    for m in MODELS:
        note = check_local(PHASE, m)
        must(
            note["items"] == sum(SIZES.values()) and note["env"] == frozen["environment"][m],
            "Workflow mismatch",
        )
        path = folder(PHASE, m)
        starts = sorted(path.glob("launch-*.json"))
        must(
            1 <= len(starts) <= 3 and {json_read(f)["image"] for f in starts} == {frozen["image"]},
            "Launch mismatch",
        )
        roles[m] = dict(**note, attempt_files=len(starts), receipt=digest(path / "verified.json"))
    out = project()
    accounting = acquisition(frozen["image"])
    audit = failures(PHASE)
    for task, size in SIZES.items():
        must(out[task]["n"] == size, "Incomplete source bank")
        counts = [c for k, c in audit["counts"].items() if k.startswith(task + "/")]
        totals = [report["by_task"][task] for report in accounting.values()]
        for k in ("requests", "invalid", "retries"):
            must(sum(c[k] for c in counts) == sum(c[k] for c in totals), "Missing calls")
    must(
        audit["failures"] == sum(c["total"]["invalid"] for c in accounting.values()),
        "Failure mismatch",
    )
    put(
        STAGE,
        dict(
            freeze=digest(FROZEN),
            tasks=out,
            roles=roles,
            charges=accounting,
            formats=digest(FORMATS),
        ),
    )
    kinds = shape_counts()
    must(sum(kinds.values()) == audit["failures"], "Failed count")
    for k, v in kinds.most_common():
        print(v, *k, sep=" | ")
    print("Blind completion", {k: v["complete"] for k, v in out.items()})
    print("Failures", audit["failures"], audit["reasons"], "review digest", digest(STAGE))


def verify_stage(frozen):
    data = json_read(STAGE)
    must(data["freeze"] == digest(FROZEN) and data["formats"] == digest(FORMATS), "Stage receipt")
    formats = json_read(FORMATS)
    must(
        formats["failures_digest"]
        == fingerprint(json_read(WORK / "private" / PHASE / "format-cases.json")),
        "Changed failure chains",
    )
    must(
        set(data["tasks"]) == set(SIZES) and set(data["roles"]) == set(MODELS),
        "Both tasks and all four models required",
    )
    for t, n in SIZES.items():
        k = data["tasks"][t]
        raw, work = paths(t)
        must(
            k["n"] == n and k["ballots"] == digest(raw) and k["work"] == digest(work),
            "Changed prediction or work bank",
        )
        must(digest(P / (t + ".proposed.jsonl")) == frozen["rosters"][t], "Changed roster")
    for m in MODELS:
        r = data["roles"][m]
        must(data["charges"][m]["history"] == attempts(m, frozen["image"]), "Launch chain changed")
        must(
            r["receipt"] == formats["sources"][m] == digest(folder(PHASE, m) / "verified.json"),
            "Changed receipt",
        )
        must(r["env"] == frozen["environment"][m], "Changed environment")
        count = sum(len(block["entries"]) for block in read_blocks(PHASE, m))
        must(r["items"] == count == sum(SIZES.values()), "Missing predictions")
    load.cache_clear()
    must(project() == data["tasks"], "Prediction recount failed")
    return data


def sign(reviewed, description, risk):
    frozen = verify()
    verify_stage(frozen)
    must(
        reviewed == digest(STAGE) and len(description) >= 25 and len(risk) >= 20,
        "Record an explicit diagnosis against the reviewed digest",
    )
    put(
        REVIEW,
        dict(
            reviewed_stage=reviewed,
            reviewer="Lead Codex",
            reviewed_at=json_read(REVIEW)["reviewed_at"] if REVIEW.exists() else now(),
            diagnosis=description,
            risk=risk,
            decision="preserve_all_deferrals",
            failed_calls=json_read(FORMATS)["failures_digest"],
        ),
    )
    record = dict(
        freeze=digest(FROZEN),
        checks=reviewed,
        formats=digest(FORMATS),
        review=digest(REVIEW),
        rosters=frozen["rosters"],
        predictions=json_read(STAGE)["tasks"],
        parent=json_read(JOINT)["parent"] if JOINT.exists() else git("rev-parse", "HEAD"),
        sealed_at=json_read(JOINT)["sealed_at"] if JOINT.exists() else now(),
    )
    put(JOINT, record)
    print("Both prediction sets sealed. Commit prior to any local key access.", digest(JOINT))


def verified_joint():
    frozen = verify()
    committed([JOINT, STAGE, REVIEW, FORMATS])
    j = json_read(JOINT)
    must(git("merge-base", j["parent"], "HEAD") == j["parent"], "Missing pre-join lineage")
    data = verify_stage(frozen)
    must(
        j["freeze"] == digest(FROZEN)
        and j["checks"] == digest(STAGE)
        and j["review"] == digest(REVIEW)
        and j["formats"] == digest(FORMATS)
        and j["predictions"] == data["tasks"]
        and j["rosters"] == frozen["rosters"],
        "Joint receipt mismatch",
    )
    decision = json_read(REVIEW)
    must(
        decision["reviewed_stage"] == digest(STAGE)
        and decision["decision"] == "preserve_all_deferrals"
        and decision["failed_calls"] == json_read(FORMATS)["failures_digest"],
        "Review required",
    )
    return j


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--accept-reviewed", nargs=3, metavar=("DIGEST", "DIAGNOSIS", "RISK"))
    args = cli.parse_args()
    if args.accept_reviewed:
        sign(*args.accept_reviewed)
    else:
        inspect()
