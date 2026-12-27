"""Second local audit of every rejected delivery before unblinding. No answer keys.

Use a separate syntax recognizer for the terminal decision. Retain the old
delivery, even when a new layout change could produce a valid response.
No model text or ID is emitted.
"""

from pathlib import Path
from collections import Counter
from hashlib import sha256
import gzip
import re
import json
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "frozen.json").read_text())["frozen"]
BASE = ROOT.parents[1] / "artifacts/reviewer/draft_eval/private/evaluation"
SPECIAL = re.compile(r"<\|[^>\n]+?\|>|</?(?:s|start_of_turn|end_of_turn|think)>|\[/?INST\]", re.I)
FINAL = re.compile(r"verdict(?:[ \t]*:[ \t]*|[ \t]+)(yes|no)[.!]?", re.I)


def parse_status(raw, writer):
    s = raw.strip()
    lines = s.splitlines()
    if not lines:
        return "empty"
    if SPECIAL.search(s) or "\ufffd" in s or "\x00" in s:
        return "special token"
    if writer:
        if (
            max(
                len(t.encode("utf-8")) + 2 * t.count(" ")
                for t in (s, unicodedata.normalize("NFC", s))
            )
            > 384
        ):
            return "writer over limit"
        if not any(x.isalpha() for x in "".join(lines[:-1])):
            return "no writer rationale"
    last = lines[-1].strip().replace("**", "").strip()
    if FINAL.fullmatch(last):
        return "valid"
    if not re.search(r"(?i)\bverdict\b", s):
        return "no marker"
    if not re.search(r"(?i)\bverdict\b", last):
        return "early marker"
    if re.match(r"(?i)verdict(?:\s*:\s*|\s+)(yes|no)\b", last):
        return "trailing content"
    if re.search(r"(?i)verdict(?:\s*:\s*|\s+)(yes|no)\b", last):
        return "embedded marker"
    return "other noncanonical"


def encoded(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def audit():
    rejected = Counter()
    raw = Counter()
    missed = Counter()
    total = 0
    receipts = json.loads((ROOT / "predictions" / "format-audit.json").read_text())
    chain = json.loads((BASE / "format-cases.json").read_text())
    require(
        sha256(encoded(chain)).hexdigest() == receipts["failures_digest"], "Changed failure bank"
    )
    for m in LOCK["environment"]:
        folder = BASE / LOCK["worker"] / m
        marker = json.loads((folder / "complete.json").read_text())
        require(
            sha256((folder / "verified.json").read_bytes()).hexdigest() == receipts["sources"][m],
            "Changed stage",
        )
        for j, digest in enumerate(marker["blocks"]):
            blob = (folder / f"block-{j:03}.json.gz").read_bytes()
            require(sha256(blob).hexdigest() == digest, "Corrupt block")
            for entry in json.loads(gzip.decompress(blob))["body"]["entries"]:
                for c in entry["calls"].values():
                    for a in c["attempts"]:
                        status = parse_status(a["text"], m == "qwen")
                        require(
                            (a["answer"] is None) == (status != "valid"), "Eligibility mismatch"
                        )
                        total += 1
                    if c["vote"] is None:
                        one, two = c["attempts"]
                        require(
                            not c["layout"] and two["answer"] is None and c["delivered"] is None,
                            "Ineligible omission",
                        )
                        raw[sha256(encoded(c)).hexdigest()] += 1
                        rejected[f"{m} / {parse_status(two['text'], m == 'qwen')}"] += 1
                        ends = (
                            "both stops"
                            if one["eos"] and two["eos"]
                            else "one or more length limits"
                        )
                        missed[ends] += 1
    require(raw == Counter(x["digest"] for x in chain), "Not the same rejected entries")
    return dict(
        checked=total,
        rejected=len(chain),
        reason=dict(rejected),
        endings=dict(missed),
        failure_bank=receipts["failures_digest"],
    )


if __name__ == "__main__":
    text = json.dumps(audit(), sort_keys=True, indent=2) + "\n"
    if "--record" in sys.argv:
        path = ROOT / "predictions" / "failure-check.json"
        if path.exists():
            require(text == path.read_text(), "Changed independent diagnostics")
        else:
            path.write_text(text)
    print(text)
