"""Mandatory, label-free diagnosis of any >1% incomplete natural grids.

Only genuine deferrals after a valid request and its sole retry may survive
this review. A record is never repaired here. Unverified outputs cannot pass.
"""

from common import READERS, digest, encode, json_read, sha
from roster import PUBLIC, readout


def cases(receipt):
    bad = []
    for t, stats in receipt["stats"].items():
        n = 0
        for i in range(stats["items"]):
            counter = 0
            for role in ("qwen", *READERS):
                batch = readout(role, t, i)
                for key, c in batch["calls"].items():
                    if key not in {"w0", "w1", "w2", "d0", "d1", "d2"} or c["vote"] is not None:
                        continue
                    a = c["attempts"]
                    if (
                        len(a) != 2
                        or any(x["answer"] is not None for x in a)
                        or any(not x["output_ids"] or not x["text"].strip() for x in a)
                        or c["delivered"] is not None
                        or c.get("layout")
                    ):
                        raise ValueError("Cannot classify as an exhausted format deferral")
                    bad.append(
                        {
                            "task": t,
                            "rank": i,
                            "model": role,
                            "slot": key,
                            "tokens": [len(x["output_ids"]) for x in a],
                            "stop": [x["eos"] for x in a],
                            "raw_digest": sha(encode(c)),
                        }
                    )
                    counter += 1
            n += int(counter > 0)
        if n != stats["incomplete"]:
            raise ValueError("Every incomplete grid needs a diagnosis")
    return bad


def require(stage, receipt):
    if not receipt["review_required"]:
        return
    p = PUBLIC / f"{stage}.diagnosis.json"
    if not p.is_file():
        raise RuntimeError("Must diagnose incomplete natural grids before proceeding")
    decision = json_read(p)
    evidence = cases(receipt)
    if (
        not evidence
        or decision.get("failures") != evidence
        or decision.get("stage_sha256") != digest(PUBLIC / f"{stage}.json")
        or decision.get("conclusion") != "retain_all_as_deferrals"
        or decision.get("implementation_fault") is not False
        or decision.get("changed") is not False
        or any(not decision.get(k) for k in ("reviewer", "reviewed_at", "diagnosis", "risk"))
    ):
        raise ValueError("Missing or invalid technical assessment")
