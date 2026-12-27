"""Independent static check against the old blind ballots and public task digests.

No import of the form builder, original text bank, keys or joined decisions.
Only counts and file digests leave this command.
"""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "artifacts/reviewer"
SEALED = "25354c6cf2f80b00b597d2123da38b6875e31dd18536721acd58af413e52ea3d"
EMBED = re.compile(rb'<script id="packet" type="application/json">([^<>]*)</script>')


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def check(ok):
    if not ok:
        raise ValueError("Failed independent form check")


def rank(name, uid):
    check(re.fullmatch("tabfact-[0-9a-f]{24}", uid))
    return sha(f'[730137,"{name}","{uid}"]'.encode()), uid


def read_form(blob):
    values = EMBED.findall(blob)
    check(len(values) == 1)
    data = json.loads(values[0])
    check(set(data) == {"items", "notice", "packet"})
    check(
        sha(data["notice"].encode())
        == "2b53353b6008c8f69e879eb6433c438467cbc16f2f84f30ba6c11c9f1f951563"
    )
    shell = blob.replace(values[0], b"__OFFLINE_PACKET__")
    check(shell == Path(__file__).with_name("workbook.html").read_bytes())
    public = {k: data[k] for k in ("items", "notice")}
    payload = json.dumps(public, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    check(data["packet"] == sha(shell + payload.encode()))
    check(b"connect-src 'none'" in shell and b"default-src 'none'" in shell)
    check(not re.search(rb"(?i)https?://|href=|src=|fetch\(|localStorage|innerHTML", shell))
    check(
        not re.search(rb"(?i)qwen|gemma|mistral|llama|unanimous|disputed|drafts?|tabfact-", shell)
    )
    check(not re.search(rb"(?i)tabfact-[0-9a-f]{24}|\d+-\d+-\d+\.html\.csv", values[0]))
    return data


def recover_hash(item):
    check(set(item) == {"caption", "rows", "claim"})
    rows = item["rows"]
    check(len(rows) >= 2 and len(rows[0]) >= 2 and len({len(r) for r in rows}) == 1)
    table = "\r\n".join("#".join(row) for row in rows)
    text = (
        "Is the claim entailed by the table? Answer YES if entailed and NO otherwise.\n\n"
        f"Caption: {item['caption']}\nTable (first row is the header, # separates columns):\n"
        f"{table}\n\nClaim: {item['claim']}"
    )
    return sha(text.encode())


def complete(votes):
    return all(v is not None for row in votes for v in row)


def audit():
    seal = (ROOT / "studies/draft_eval/predictions/joint.json").read_bytes()
    check(sha(seal) == SEALED)
    release = json.loads(seal)
    raw = (BASE / "draft_eval/private/evaluation/tabfact.blind.jsonl").read_bytes()
    roster = (ROOT / "studies/drafts/results/v2/tabfact.proposed.jsonl").read_bytes()
    check(sha(raw) == release["predictions"]["tabfact"]["ballots"])
    check(sha(roster) == release["rosters"]["tabfact"])
    tasks = {}
    for line in roster.splitlines():
        row = json.loads(line)
        tasks[row["id"]] = row["task_sha256"]
    ballots = {r["id"]: r for r in map(json.loads, raw.splitlines())}
    check(len(ballots) == len(tasks) == len(set(tasks.values())) == 1700)
    check(ballots.keys() == tasks.keys())
    unanimous, disputed = [], []
    for uid, data in ballots.items():
        votes = data["drafts"]
        if votes.count(None):
            continue
        if votes.count(1) in (1, 2):
            disputed.append(uid)
        else:
            unanimous.append(uid)
    check(len(unanimous) == 1533 and len(disputed) == 165)
    controls = sorted(unanimous, key=lambda uid: rank("controls", uid))[:165]
    chosen = disputed + controls
    output = {}
    for name in ("first", "second"):
        raw = (BASE / f"review_value/human/{name}/workbook.html").read_bytes()
        data = read_form(raw)
        expected = sorted(chosen, key=lambda uid: rank(name, uid))
        check([recover_hash(i) for i in data["items"]] == [tasks[uid] for uid in expected])
        check(not any(src["group"].encode() in raw for src in ballots.values()))
        output[name] = {"file_sha256": sha(raw), "reconstructed_exactly": len(expected)}
    check(output["first"] != output["second"])
    # Count incomplete reviews only after all memberships and source bytes have matched.
    return {
        "readers": output,
        "split": len(disputed),
        "split_incomplete": sum(not complete(ballots[uid]["votes"]) for uid in disputed),
        "unanimous": len(controls),
        "unanimous_incomplete": sum(not complete(ballots[uid]["votes"]) for uid in controls),
        "omitted_invalid": 1700 - len(disputed) - len(unanimous),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
