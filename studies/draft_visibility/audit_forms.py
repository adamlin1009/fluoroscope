"""Separate ballot enumeration and public receipt match. No reference label file."""

from collections import defaultdict
from fractions import Fraction
from itertools import permutations
import hashlib
import json
import re

from studies.review_value.human.audit import audit as previous

from .archive import OLD, ROOT, BANK, PRIVATE, check, sha, records


def rank(seed, tag, uid):
    encoded = json.dumps([seed, tag, uid], ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def exact():
    keys = defaultdict(list)
    path = BANK / "projection/decisions.jsonl"
    check(
        sha(path)
        == json.loads((OLD / "predictions/joint.json").read_bytes())["projection"]["decisions"],
        "Projection hash",
    )

    def vote(v):
        return None if None in v else int(sum(v) > 1)

    for row in records(path):
        if row["corpus"] == "stints":
            continue
        check("label" not in row, "Labels")
        s = v = issued = jump = 0
        b = vote(row["blind"])
        for p in permutations(range(6), 3):
            x = [row["drafts"][i] for i in p]
            if None in x or min(x) == max(x):
                continue
            s += 1
            d = vote([row["reads"][j][i] for j, i in enumerate(p)])
            if b != d:
                v += 1
                issued += None not in (b, d)
                jump += (int(d == 1) - int(d == 0)) - (int(b == 1) - int(b == 0))
        keys[row["id"]].append((row["corpus"], s, v, issued, jump))
    cells = defaultdict(list)
    for uid, obs in keys.items():
        check(len(obs) == 2 and obs[0][0] == obs[1][0], "Wrong pair")
        s, v, i, h = [sum(k) for k in list(zip(*obs, strict=True))[1:]]
        tag = (
            "no_split"
            if not s
            else "unchanged"
            if not v
            else (
                ("flip_" if i else "issuance_")
                + ("low" if abs(h) <= 60 else "mid" if abs(h) <= 180 else "high")
            )
        )
        cells[obs[0][0], tag].append((uid, abs(h)))
    return cells


def audit():
    prior = previous()
    check(
        prior == json.loads((ROOT / "studies/review_value/human/audit.json").read_bytes()),
        "Earlier package changed",
    )
    root = PRIVATE / "human"
    data = json.loads((root / "coordinator/receipt.json").read_bytes())
    specs = data["design"]["strata"]
    cells = exact()
    check(len(cells) == len(specs) and sum(len(x) for x in cells.values()) == 7647, "Strata")
    known = {}
    assignment = {}
    for key, g in cells.items():
        n = len(g)
        size = sum(len(v) for k, v in cells.items() if k[0] == key[0])
        known[key] = Fraction(max(x for _, x in g) ** 2 * n**3, size**2 * max(1, n - 1))
        assignment[key] = min(10, n)
    # Enumerate the list of all potential next seats, maximizing marginal savings.
    seats = sorted(
        (-w / Fraction(i * (i + 1)), k)
        for k, w in known.items()
        for i in range(assignment[k], len(cells[k]))
    )
    for _, key in seats[: 450 - sum(assignment.values())]:
        assignment[key] += 1
    pool = []
    for h in specs:
        k = (h["task"], h["stratum"])
        n = assignment[k]
        check(len(cells[k]) == h["N"] and n == h["n"] and n / h["N"] == h["pi"], "Allocation")
        pool.extend(
            sorted((uid for uid, _ in cells[k]), key=lambda v: rank(731202, "sample", v))[:n]
        )
    check(len(set(pool)) == 450, "Nonunique sample")
    public = {r["item"]: r["task_sha256"] for r in records(OLD / "manifests/roster.ndjson")}
    for role in ("first", "second"):
        path = root / role / "workbook.html"
        check(sha(path) == data["forms"][role], "Form changed")
        html = path.read_bytes()
        check(b"default-src 'none'" in html and b"connect-src 'none'" in html, "Network allowed")
        contents = re.findall(
            rb'<script id="packet" type="application/json">(.*?)</script>', html, re.S
        )
        check(len(contents) == 1 and b"<" not in contents[0], "Insecure script embedding")
        table = json.loads(contents[0])
        check(set(table) == {"items", "notice", "packet"}, "Unknown packet fields")
        for uid, q in zip(
            sorted(pool, key=lambda v: rank(731202, role, v)), table["items"], strict=True
        ):
            check(set(q) == {"before", "after", "rows", "raw", "claim", "rule"}, "Extra columns")
            check(
                public[rank(730109, "item-receipt", uid)]
                == hashlib.sha256(q["raw"].encode()).hexdigest(),
                "Wrong issue order or prompt",
            )
            check(uid.encode() not in contents[0], "ID in payload")
    return dict(prior=prior, new=data, full_input_matches=2 * len(pool))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
