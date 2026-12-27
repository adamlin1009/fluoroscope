"""Preserve a retired technical protocol before activating a fresh pilot.

This records no answers or reference labels. It does not recode a failed grid.
The archived sources are exactly the bytes listed in the original seal.
"""

import argparse
from collections import Counter
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from common import BASE, HERE, MODELS, TASKS, TINY, digest, encode, json_read, put, sha


def collect():
    from metrics import batch_summary, feasibility
    from pilot import validate
    from roster import PUBLIC, ROOT, SEAL, VERSION, output, readout
    from seal import check

    frozen = check()
    if (ROOT / "label-access.json").exists() or (PUBLIC / "sizes.json").exists():
        raise RuntimeError("Only a blind technical failure can be quarantined here")
    tiny = validate("tiny")
    if not tiny["review_required"] or tiny != json_read(PUBLIC / "tiny.json"):
        raise RuntimeError("Expected failed technical cohort with a valid ledger")
    ledger = {}
    repeat = []
    categories = {}
    for role in MODELS:
        counts = Counter()
        for t in TASKS:
            for i in range(TINY):
                for again in (False, True) if not i else (False,):
                    batch = readout(role, t, i, again)
                    raw = output(role, t, i, again)
                    ledger[str(raw.relative_to(ROOT))] = digest(raw)
                    if again:
                        repeat.append(batch)
                        continue
                    for call in batch["calls"].values():
                        counts["requests"] += 1
                        counts["invalid"] += int(call["vote"] is None)
                        counts["model_retries"] += len(call["attempts"]) - 1
                        for j, a in enumerate(call["attempts"]):
                            if a["answer"] is not None:
                                continue
                            where = "first" if j == 0 else "retry"
                            tip = a["text"].strip().splitlines()
                            if not tip:
                                kind = "empty"
                            elif not a["eos"]:
                                kind = "limit"
                            elif len(tip) == 1:
                                kind = "one_line"
                            elif tip[0].strip().upper().startswith("VERDICT"):
                                kind = "marker_first"
                            else:
                                kind = "other"
                            counts[where + "_" + kind] += 1
        categories[role] = dict(counts)
    if set(ledger) != {
        str(f.relative_to(ROOT))
        for sub in ["predictions", "repeat"]
        for f in (ROOT / sub).rglob("*.json")
    }:
        raise ValueError("Unexpected records in interrupted pilot")
    put(PUBLIC / "timing_48.json", feasibility(tiny))
    put(PUBLIC / "outputs.sha256.json", ledger)
    paths = [*json_read(SEAL)["files"], str(SEAL.relative_to(HERE))]
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as z:
        for path in sorted(paths):
            entry = ZipInfo(path)
            entry.compress_type = ZIP_DEFLATED
            z.writestr(entry, (HERE / path).read_bytes())
    dest = HERE / "frozen" / (VERSION + ".code.zip")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(buffer.getvalue())
    if dest.read_bytes() != buffer.getvalue():
        raise ValueError("Different archived files")
    obj = {
        "seal": frozen,
        "archive": digest(dest),
        "count": len(ledger),
        "batches": sha(encode(ledger)),
        "formats": categories,
        "repeated": batch_summary(repeat),
        "technical": digest(PUBLIC / "tiny.json"),
        "timing": digest(PUBLIC / "timing_48.json"),
    }
    put(PUBLIC / "quarantine.json", obj)
    print("Archived", VERSION, "with", obj["count"], "verified batches", categories)
    verify(VERSION)


def verify(version):
    seal = HERE / "frozen" / (version + ".json")
    archive = HERE / "frozen" / (version + ".code.zip")
    logs = HERE / "results" / version
    private = BASE / "runs" / version
    q = json_read(logs / "quarantine.json")
    if q["seal"] != digest(seal) or q["archive"] != digest(archive):
        raise ValueError("Original commitment changed")
    paths = {**json_read(seal)["files"], str(seal.relative_to(HERE)): digest(seal)}
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(paths) or any(
            sha(z.read(p)) != value for p, value in paths.items()
        ):
            raise ValueError("Bad archive")
    records = json_read(logs / "outputs.sha256.json")
    if (
        q["batches"] != sha(encode(records))
        or len(records) != q["count"]
        or any(digest(private / k) != v for k, v in records.items())
    ):
        raise ValueError("Original raw data changed")
    if q["timing"] != digest(logs / "timing_48.json") or q["technical"] != digest(
        logs / "tiny.json"
    ):
        raise ValueError("Original technical totals changed")
    if (private / "label-access.json").exists() or (logs / "sizes.json").exists():
        raise ValueError("Unexpected downstream use of quarantined cohort")
    print("Verified quarantined cohort", version, "and all original digests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument("--retire-technical", action="store_true")
    a.add_argument("--verify", choices=["v1", "v2", "v3"])
    opts = p.parse_args()
    collect() if opts.retire_technical else verify(opts.verify)
