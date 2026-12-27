"""Offline only. Make separate copies for readers, then route their original exports."""

import argparse
import json
from pathlib import Path

from studies.review_value.human import workflow as old
from studies.review_value.human.forms import PRIVATE as EARLY
from studies.review_value.human.forms import archive, select
from . import annotation as main
from .archive import HERE, check
from .audit_forms import audit

OUT = Path.home() / "Fluoroscope-annotation"
DEST = OUT / "give-separately"
INDEX = {"A": EARLY, "B": main.HOME}
ROLES = ("first", "second", "third")


def originals(group):
    if group == "A":
        frame, notice = archive()
        return old, (EARLY, select(frame), notice)
    _, cases, meta, notice = main.bundle()
    return main, (main.HOME, cases, meta, notice)


def check_receipt():
    check(
        audit() == json.loads((HERE / "results/workbooks.json").read_bytes()),
        "Original form verification failed",
    )


def copy_form(group, role):
    number = ROLES.index(role) + 1
    dst = DEST / f"{group}{number}.html"
    old.store(dst, (INDEX[group] / role / "workbook.html").read_bytes(), True)
    return str(dst)


def prepare():
    check_receipt()
    for folder in (OUT, DEST):
        folder.mkdir(mode=0o700, exist_ok=True)
        check(
            not folder.is_symlink() and folder.stat().st_mode & 0o077 == 0,
            "Need a private directory",
        )
    return [copy_form(group, role) for group in INDEX for role in ROLES[:2]]


def load_form(group, role):
    study, args = originals(group)
    forms, _ = study.prepare(*args, False)
    if role != "third":
        return forms[role]
    # A third form must have already been generated from the two locked returns.
    root, cases = args[:2]
    ref = json.loads((root / "coordinator/referrals.json").read_bytes())
    by_id = {c.uid: c for c in cases}
    ids = ref["referral_order" if group == "A" else "order"]
    check(ids, "No referrals")
    referred = [by_id[x] for x in ids]
    if group == "A":
        return study.issue(root, role, referred, args[-1], False)
    return study.issue(root, referred, role, args[-1], False)


def receive(code, path):
    group, role = code[0], ROLES[int(code[1]) - 1]
    check(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 2_000_000,
        "Invalid file",
    )
    form = load_form(group, role)
    data = path.read_bytes()
    if group == "A":
        old.validate(data, form[1], form[0])
    else:
        main.valid_return(data, form)
    dst = INDEX[group] / "returns" / (role + ".json")
    old.store(dst, data, True)
    return {"accepted": code, "items": len(form[0]), "sha256": old.digest(data)}


def stage(group, action):
    study, args = originals(group)
    run = old.disposition if group == "A" else main.resolve
    if action == "analyze":
        run(*args, "verify")
        if group == "A":
            from studies.review_value.human.score import run as score

            score()
            return str(args[0] / "coordinator/sensitivity.json")
        return main.execute("analyze")
    result = run(*args, action)
    if action == "refer" and result.get("referred", result.get("referrals")):
        result["give_only_to_third"] = copy_form(group, "third")
    return result


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    command = p.add_subparsers(dest="action", required=True)
    command.add_parser("prepare")
    receivep = command.add_parser("receive")
    receivep.add_argument("code", choices=[f"{g}{i}" for g in "AB" for i in range(1, 4)])
    receivep.add_argument("file", type=Path)
    for k in ("refer", "seal", "verify", "analyze"):
        command.add_parser(k).add_argument("group", choices=("A", "B"))
    a = p.parse_args()
    if a.action == "prepare":
        result = prepare()
    elif a.action == "receive":
        result = receive(a.code, a.file)
    else:
        result = stage(a.group, a.action)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli()
