"""Post-outcome, label-free diagnostic requested about Mistral.

Use only the sealed evaluation worker and its receipt. Do not recover verdicts,
change decisions, access pilot outputs, or infer whether any vote was correct.
"""

import gzip
import json
import re
from hashlib import sha256
from collections import Counter

from inspect_failures import BASE, LOCK, ROOT, encoded, require, parse_status

MARKER = re.compile(r"(?i)\bverdict\b")
MENTION = re.compile(r"(?i)\bverdict(?:[ \t]*:[ \t]*|[ \t]+)(yes|no)\b")


def mentions(text):
    cleaned = text.replace("**", "")
    found = MENTION.findall(cleaned.lower())
    if len(MARKER.findall(cleaned)) != 1 or len(found) != 1:
        return None
    return found[0]


def check(c, summary, reasons):
    attempts = c["attempts"]
    first = attempts[0]
    summary["requests"] += 1
    if first["answer"] is not None:
        summary["valid_first"] += 1
        require(c["vote"] is not None and len(attempts) == 1, "Unexpected retry")
        return
    if c["layout"] is not None:
        summary["layout"] += 1
        require(c["vote"] is not None and len(attempts) == 1, "Unexpected layout")
        return
    a, b = attempts
    summary["retries"] += 1
    if c["vote"] is not None:
        summary["valid_retry"] += 1
        return
    summary["rejected"] += 1
    reasons[parse_status(b["text"], False)] += 1
    summary["both_stop"] += int(a["eos"] and b["eos"])
    left, right = mentions(a["text"]), mentions(b["text"])
    summary["single_explicit_initial"] += int(left is not None)
    summary["single_explicit_retry"] += int(right is not None)
    summary["two_explicit_same"] += int(left is not None and left == right)
    summary["two_explicit_different"] += int(
        left is not None and right is not None and left != right
    )


def summarize():
    path = BASE / LOCK["worker"] / "mistral"
    joint = json.loads((ROOT / "predictions/joint.json").read_text())
    fmt = (ROOT / "predictions/format-audit.json").read_bytes()
    require(sha256(fmt).hexdigest() == joint["formats"], "Unverified diagnostic")
    ledger = (ROOT / "predictions/checks.json").read_bytes()
    require(sha256(ledger).hexdigest() == joint["checks"], "Not the verified evaluation")
    raw = (path / "complete.json").read_bytes()
    require(
        sha256(raw).hexdigest() == json.loads(ledger)["charges"]["mistral"]["complete"],
        "Changed worker",
    )
    groups = {"natural": set(("d0", "d1", "d2")), "advice": {"yes", "no"}, "blind": {"blind"}}
    counts = {k: Counter() for k in groups}
    reasons = {k: Counter() for k in groups}
    failed = Counter()
    for index, digest in enumerate(json.loads(raw)["blocks"]):
        blob = (path / f"block-{index:03}.json.gz").read_bytes()
        require(sha256(blob).hexdigest() == digest, "Changed block")
        for row in json.loads(gzip.decompress(blob))["body"]["entries"]:
            for name, call in row["calls"].items():
                (group,) = (k for k, keys in groups.items() if name in keys)
                check(call, counts[group], reasons[group])
                if call["vote"] is None:
                    failed[sha256(encoded(call)).hexdigest()] += 1
    failures = json.loads((BASE / "format-cases.json").read_bytes())
    require(
        sha256(encoded(failures)).hexdigest() == json.loads(fmt)["failures_digest"],
        "Changed failure digest",
    )
    require(
        failed == Counter(v["digest"] for v in failures if v["model"] == "mistral"), "Missing retry"
    )
    for k, cnt in counts.items():
        total = Counter()
        for name, q in json.loads(fmt)["counts"].items():
            if name.endswith("/mistral/" + k):
                total.update(q)
        require(
            cnt["valid_first"] == total["requests"] - total["initial_invalid"]
            and cnt["rejected"] == total["invalid"]
            and cnt["layout"] == total["layout"]
            and cnt["retries"] == total["retries"],
            "Mismatch",
        )
    return {
        "source_check": joint["checks"],
        "counts": counts,
        "retry_syntax_among_rejections": reasons,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(), sort_keys=True, indent=2))
