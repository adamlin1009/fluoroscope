"""Offline, post-scoring cross-check from completed jobs to the scored rows.

Run with python -m studies.review_or_resample.publication.raw_recount. The CLI
requires the scored release manifest and writes nothing. No study modules are
imported. The checks share the frozen wire, formatting and serialization rules.
They trust the prior host checks of token decoding, template input hashes and
retry context limits. The committed forecasts are compared by name, never
refit or rerun. References, prices and statistical estimates are out of scope.
"""

from collections import Counter
import gzip
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
from unicodedata import normalize

WRITERS = ("qwen", "olmo")  # seed collision priority matters
PANEL = ("llama", "gemma", "mistral")
READERS = (*PANEL, "phi")
ANCHOR = ("anchor", 0)
FIRST = ("w0", "w1", "w2")
FIELDS = ("id", "pred", "confidence", "feature_s", "feature_wall_s")
WORLD_TABLES = ("blind", "blind_recovered", "frozen", "recovered")
ZERO = (None, 0, 0, 0, 0, 0)


class Mismatch(ValueError):
    """Only static category descriptions may reach the terminal."""


def _check(ok, category):
    if not ok:
        raise Mismatch(category)


def _encode(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _stamp(value):
    return sha256(_encode(value)).hexdigest()


def _bytes(path, expected):
    data = path.read_bytes()
    _check(sha256(data).hexdigest() == expected, "File receipt")
    return data


def _lines(path, expected):
    digest = sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            yield json.loads(line)
    _check(digest.hexdigest() == expected, "Record receipt")


def _seed(*parts):
    # Generation order and draw seeds use the older seed, unlike item routing.
    return int(_stamp([20261226, *parts])[:8], 16)


def _identities(roster, model, taken):
    result = {}
    for uid in sorted(roster):
        for counter in range(100):
            wire = _stamp([730109, "wire", model, uid, counter])
            if model in WRITERS:
                seeds = {_seed("draw", wire, i) for i in range(6)}
                if len(seeds) != 6 or not seeds.isdisjoint(taken):
                    continue
                taken.update(seeds)
            result[uid] = wire
            break
        else:
            raise Mismatch("Draw seed collisions")
    _check(len(set(result.values())) == len(roster), "Request identity")
    return result


def _positions(case, model):
    if model == "phi" and not case["phi"]:
        return {}
    slots = [(w, i) for i in range(6) for w in WRITERS]
    if case["corpus"] == "stints" and model in PANEL:
        slots.append(ANCHOR)
    # Invert the anonymous permutation directly. Null drafts retain positions.
    ranks = {_stamp([730109, "advice", model, case["id"], *slot]): slot for slot in slots}
    _check(len(ranks) == len(slots), "Ambiguous advice ranks")
    return {ranks[key]: f"a{i}" for i, key in enumerate(sorted(ranks))}


_MARK = r"VERDICT(?:[ \t]+|[ \t]*:[ \t]*)(YES|NO)"
_FINAL = re.compile(_MARK + r"[.!]?", re.I)
_BAD = re.compile(
    r"[\x00\ufffd]|<\|[^>\n]+?\|>|</?(?:think|s|start_of_turn|end_of_turn)>|\[/?INST\]", re.I
)


def _verdict(line):
    return _FINAL.fullmatch(line.replace("**", "").strip())


def _parse(text, writer):
    text = text.strip()
    if not text or _BAD.search(text):
        return None
    *reason, last = text.splitlines()
    vote = _verdict(last)
    if not vote:
        return None
    if writer:
        if not any(c.isalpha() for line in reason for c in line):
            return None
        for form in (text, normalize("NFC", text)):
            if len(form.encode()) + 2 * form.count(" ") > 384:
                return None
    return int(vote[1].upper() == "YES")


_PREFIX = r"(?P<v>(?:\*\*)?" + _MARK
_SUFFIX = r"(?:\*\*)?)"
_FIXES = (
    ("parenthetical", _PREFIX + r"[.!]?" + _SUFFIX + r"[ \t]+(?P<r>\(.*\)[.!]?)"),
    ("opening_punctuation", _PREFIX + _SUFFIX + r"[ \t]*[:.,!–—-][ \t\n]+(?P<r>.+)"),
    ("parenthesis_at_end", r"(?P<r>.+?)\s+\([ \t]*(?P<v>(?:\*\*)?VERDICT[^\n()]+?)[ \t]*\)[.!]?"),
    ("newline", r"(?P<r>.*[.!?,:;–—])[ \t]+(?P<v>(?:\*\*)?VERDICT[^\n]*)"),
)


def _layout(text, writer):
    """Try a single unambiguous layout repair of an unparsed first attempt."""
    s = text.strip()
    if len(re.findall(r"\bVERDICT\b", s, re.I)) != 1:
        return None
    lines = s.splitlines()
    indices = [i for i, line in enumerate(lines) if _verdict(line)]
    if len(lines) > 1 and len(indices) == 1:
        index = indices[0]
        name = "standalone" if index else "opening_line"
        verdict = lines.pop(index).strip()
        reason = "\n".join(lines).strip()
    else:
        for method, pattern in _FIXES:
            if match := re.fullmatch(pattern, s, re.I | re.S):
                name, verdict, reason = method, match["v"], match["r"].strip()
                break
        else:
            return None
    if re.search(r"^\s*(?:\*\*)?(?:YES|NO)\b[.!]?(?:\*\*)?\s*$", reason, re.I | re.M):
        return None
    candidate = reason + "\n" + verdict
    if any(c.isalpha() for c in reason) and _parse(candidate, writer) is not None:
        return name, candidate
    return None


def _bill(vote, events):
    # Metering is a second slot identifier, even for equal answers or deferrals.
    seconds = 0
    for event in events:
        seconds += event["seconds"]
    totals = (sum(a[k] for a in events) for k in ("input_tokens", "output_tokens", "cached"))
    return (vote, len(events), *totals, seconds)


def _bit(x, y):
    return type(x) is type(y) and x == y


def _chain(call, seed, writer):
    """Re-derive natural delivery and constrained recovery from decoded attempts."""
    attempts, forced = call["attempts"], call["extra"]
    _check(1 <= len(attempts) <= 2 and len(forced) <= 2, "Attempt counts")
    for i, a in enumerate(attempts):
        _check(a["seed"] == seed and a["sample"] is (writer and i == 0), "Attempt identity")
        _check(_bit(a["answer"], _parse(a["text"], writer)), "Attempt verdict")
    start = attempts[0]
    fix = _layout(start["text"], writer) if start["answer"] is None else None
    if fix or start["answer"] is not None:
        _check(len(attempts) == 1, "Unnecessary retry")
    layout, text = fix or (None, attempts[-1]["text"].strip())
    vote = _parse(text, writer)
    delivered = None if vote is None else text
    _check(
        call["layout"] == layout and call["delivered"] == delivered and _bit(call["vote"], vote),
        "Natural delivery",
    )
    _check(bool(forced) == (not writer and vote is None), "Recovery eligibility")
    second = vote
    if forced:
        _check(all(a["seed"] == 0 and a["sample"] is False for a in forced), "Forced identity")
        answer = "".join(a["text"] for a in forced).strip()
        _check(answer in ("YES", "NO"), "Forced text")
        second = int(answer == "YES")
    _check(_bit(call["second"], second), "Recovered verdict")
    return delivered, (_bill(vote, attempts), _bill(second, attempts + forced))


def _confidence(calls):
    values = []
    for key in FIRST:
        initial = calls[key]["attempts"][0]
        raw = initial["logp"]
        _check(len(raw) == initial["output_tokens"], "Probability count")
        body = raw[:-1] if initial["eos"] else raw
        if not body:
            return None
        values.append(math.fsum(body) / len(body))
    return math.fsum(values) / 3


def _released(public, private):
    """Refuse raw access until both scored reports and the same release exist."""
    manifest = json.loads((public / "results/manifest.json").read_bytes())
    for folder, key in ((public, "panel"), (public.parent / "review_value", "routing")):
        with (folder / "results" / f"{key}.json.xz").open("rb") as f:
            _check(file_digest(f, "sha256").hexdigest() == manifest["reports"][key], "Report")
    release = json.loads((private / "joined/release.json").read_bytes())
    _check(release == manifest["join"], "Scored release")
    study = json.loads((public / "manifests/commitment.json").read_bytes())
    seal = json.loads((public / "predictions/joint.json").read_bytes())
    scores = json.loads(_bytes(public / "predictions/forecasts.json", seal["forecasts"]))
    _check(
        _stamp(study) == release["study"] == seal["study"] == scores["study"]
        and _stamp(seal) == release["predictions"]
        and study["seed"] == 730109
        and re.fullmatch("[a-f0-9]{64}", study["implementation"]),
        "Study linkage",
    )
    axes = scores["axes"]
    _check(
        scores["slots"] == list(FIRST)
        and len(axes) == len(set(axes)) == 28
        and {"risk", "value"} <= set(axes),
        "Forecast names",
    )
    path = "studies/review_or_resample/manifests/selection.json"
    selection = json.loads(_bytes(public / "manifests/selection.json", study["files"][path]))
    _check(selection["selected"] == study["population"], "Population receipt")
    return release, study, seal, scores, selection


def _projected(row, field, *indices):
    vote, work = row[field], row["cost"][field]
    for i in indices:
        vote, work = vote[i], work[i]
    return vote, *(work[k] for k in ("calls", "input", "output", "cached", "seconds"))


def _reader_cells(row, model):
    def pair(field, recovered, *indices):
        return _projected(row, field, *indices), _projected(row, recovered, *indices)

    if model == "phi":
        blind = pair("solo", "solo_recovered")
        if row["fourth"] is None:
            _check(
                all(
                    r[k] is None for r in (row, row["cost"]) for k in ("fourth", "fourth_recovered")
                ),
                "Unexpected fourth reader",
            )
            return blind, None
        return blind, [pair("fourth", "fourth_recovered", i) for i in range(6)]
    j = PANEL.index(model)
    blind = pair("blind", "blind_recovered", j)
    return blind, [pair("reads", "recovered", j, i) for i in range(6)]


def _shape(row, fourth):
    for obj in (row, row["cost"]):
        for key in ("reads", "recovered"):
            _check(len(obj[key]) == 3 and all(len(v) == 6 for v in obj[key]), "Reader grid")
        for key in ("blind", "blind_recovered"):
            _check(len(obj[key]) == 3, "Unaided grid")
        for key in ("fourth", "fourth_recovered"):
            _check(len(obj[key]) == 6 if fourth else obj[key] is None, "Fourth reader grid")
        _check(len(obj["drafts"]) == 6, "Writer grid")


class _Recount:
    def __init__(self, public, private):
        self.base = private
        self.release, self.study, self.seal, self.scores, selection = _released(public, private)
        pop = private / "population"
        self.routes = json.loads(_bytes(pop / "routes.json", selection["routes"]))
        self.roster = {}
        for r in _lines(pop / "roster.jsonl", selection["selected"]):
            _check(r["id"] not in self.roster and type(r["phi"]) is bool, "Roster uniqueness")
            self.roster[r["id"]] = r
        n = len(self.roster)
        _check(
            n > 0
            and n == self.release["items"] == selection["inputs"]
            and 2 * n == self.release["writer_inputs"],
            "Population size",
        )
        self.counts = Counter(items=n)
        # Only the delivered drafts and short row signatures survive a block.
        self.texts = {}
        self.expected = {}
        self.worlds = {
            uid: {k: [] for k in WORLD_TABLES}
            for uid, r in self.roster.items()
            if r["corpus"] == "stints"
        }

    def _advice(self, uid, slot):
        w, i = slot
        if slot == ANCHOR:
            uid = self.routes[self.roster[uid]["group"]]["anchor"]
            w = "qwen"
        return self.texts[w, uid][i]

    def _job(self, part, model, ids):
        root = self.base / part / self.study["implementation"] / model
        receipt = self.seal["trace"][part + "_" + model]
        files = receipt["files"]
        job = json.loads(_bytes(root / "job.json", files["job"]))
        note = json.loads(_bytes(root / "complete.json", files["complete"]))
        job_id = _stamp(job)
        _check(
            job["study"] == self.release["study"]
            and job["part"] == part
            and job["model"] == model
            and note["complete"] is True
            and len(note["blocks"]) == receipt["blocks"]
            and receipt["items"] == len(ids),
            "Completed job linkage",
        )
        if model in WRITERS and part == "evaluation":
            _check(files == self.scores["writer_receipts"][model], "Forecast writer receipt")
        ordered = iter(sorted(ids, key=ids.__getitem__))
        payload = sha256(b"[")
        for i, digest in enumerate(note["blocks"]):
            blob = _bytes(root / f"block-{i:03}.json.gz", digest)
            block = json.loads(gzip.decompress(blob))["body"]
            _check(block["index"] == i and block["job"] == job_id, "Block linkage")
            packet = []
            for entry in block["entries"]:
                uid = next(ordered, None)
                _check(uid is not None and ids[uid] == entry["id"], "Request order")
                case, wire, calls = self.roster[uid], ids[uid], entry["calls"]
                request = {"id": wire, "task": case["task"]}
                positions = {}
                if model in WRITERS:
                    keys = ["perturbed"] if part == "probe" else [f"w{j}" for j in range(6)]
                    _check(
                        len({c["attempts"][0]["input_hash"] for c in calls.values()}) == 1,
                        "Writer prompts",
                    )
                else:
                    positions = _positions(case, model)
                    advice = [self._advice(uid, slot) for slot in positions]
                    request["advice"] = advice
                    keys = [
                        "blind",
                        *(f"a{j}" for j, text in enumerate(advice) if text is not None),
                    ]
                    hashes = {}
                    for j, text in enumerate(advice):
                        if text is not None:
                            h = calls[f"a{j}"]["attempts"][0]["input_hash"]
                            _check(hashes.setdefault(text, h) == h, "Repeated advice prompt")
                keys.sort(key=lambda k: _stamp([20261226, "order", model, wire, k]))
                _check(set(calls) == set(keys) and entry["order"] == keys, "Call roster")
                packet.append(request)
                yield uid, wire, calls, positions
            chunk = _encode(packet)
            _check(packet and sha256(chunk).hexdigest() == block["inputs"], "Input packet")
            if i:
                payload.update(b",")
            payload.update(chunk[1:-1])
            self.counts["blocks"] += 1
        payload.update(b"]")
        _check(
            next(ordered, None) is None and payload.hexdigest() == job["input_hash"], "Job inputs"
        )
        self.counts["jobs"] += 1

    def _writer(self, w, ids):
        for uid, wire, calls, _ in self._job("evaluation", w, ids):
            outputs = [_chain(calls[f"w{i}"], _seed("draw", wire, i), True) for i in range(6)]
            texts = self.texts[w, uid] = [text for text, _ in outputs]
            ready = None not in texts[:3]
            self.expected[w, uid] = {
                "drafts": _stamp([cell[0] for _, cell in outputs]),
                "confidence": _confidence(calls) if ready else None,
                "unique3": len(set(texts[:3])) if ready else None,
                "unique6": len(set(texts)) if None not in texts else None,
            }
            self.counts["writer_slots"] += 6
            self.counts["missing_drafts"] += texts.count(None)
            self.counts["invalid_starts"] += not ready
        for uid, wire, calls, _ in self._job("probe", w, ids):
            _, cell = _chain(calls["perturbed"], _seed("draw", wire, 0), True)
            self.expected[w, uid]["perturbation"] = cell[0]
            self.counts["perturbations"] += 1
        forecast = self.scores["predictions"][w]
        waiting = set(ids)
        valid = 0
        for f in _lines(self.base / "forecasts" / (w + ".jsonl"), forecast["sha256"]):
            uid = f["id"]
            _check(uid in waiting and set(f) == set(FIELDS), "Forecast roster")
            waiting.remove(uid)
            row = self.expected[w, uid]
            p = f["pred"]
            _check(_bit(f["confidence"], row["confidence"]), "First-three confidence")
            _check(
                all(
                    type(t) in (int, float)
                    and math.isfinite(t)
                    and (t == 0 if row["unique3"] is None else t > 0)
                    for t in (f["feature_s"], f["feature_wall_s"])
                ),
                "Forecast timing",
            )
            if row["unique3"] is None:
                _check(p is None, "Forecast on invalid triple")
            else:
                _check(
                    isinstance(p, dict)
                    and p.keys() == set(self.scores["axes"])
                    and all(type(x) in (float, int) and math.isfinite(x) for x in p.values()),
                    "Named forecast",
                )
                valid += 1
            row["forecast"] = _stamp(f)
        _check(
            not waiting and valid == forecast["valid"] and len(ids) == forecast["records"],
            "Forecast coverage",
        )
        self.counts["forecasted_starts"] += valid
        self.counts["risk_and_value_scores"] += 2 * valid

    def _reader(self, model, ids):
        for uid, wire, calls, positions in self._job("evaluation", model, ids):
            cells = {}
            for key, call in calls.items():
                _, cells[key] = _chain(call, _seed("reader", wire, model, key), False)
                self.counts["unaided_calls" if key == "blind" else "advised_calls"] += 1
                self.counts["reader_deferrals"] += cells[key][0][0] is None
            self.counts["skipped_advice"] += 1 + len(positions) - len(calls)
            blind = cells["blind"]
            for w in WRITERS:
                reviews = None
                if positions:
                    reviews = [cells.get(positions[w, i], (ZERO, ZERO)) for i in range(6)]
                self.expected[w, uid][model] = _stamp((blind, reviews))
            if ANCHOR in positions:
                home = self.routes[self.roster[uid]["group"]]["anchor"]
                fixed = cells.get(positions[ANCHOR], (ZERO, ZERO))
                if uid == home:
                    # Ignore the extra technical repeat on the anchor itself.
                    original = cells.get(positions["qwen", 0], (ZERO, ZERO))
                    _check([c[0] for c in fixed] == [c[0] for c in original], "Anchor repeat")
                    fixed = original
                for key, value in zip(WORLD_TABLES, (*blind, *fixed), strict=True):
                    self.worlds[uid][key].append(value[0])

    def _controls(self):
        for name in WORLD_TABLES:
            waiting = set(self.worlds)
            path = self.base / "projection" / (name + ".jsonl")
            for row in _lines(path, self.seal["projection"][name]):
                uid = row["id"]
                _check(uid in waiting, "Control roster")
                waiting.remove(uid)
                text = "" if name.startswith("blind") else self._advice(uid, ANCHOR)
                digest = sha256(text.encode()).hexdigest() if text is not None else None
                _check(
                    row["advice_hash"] == digest
                    and _encode(row["votes"]) == _encode(self.worlds[uid][name]),
                    "Control advice or votes",
                )
                self.counts["control_rows"] += 1
            _check(not waiting, "Missing controls")

    def _joined(self):
        path = self.base / "joined/decisions.jsonl"
        projection = sha256()
        for row in _lines(path, self.release["files"]["decisions"]):
            uid, w = row["id"], row["writer"]
            _check((w, uid) in self.expected, "Joined roster")
            expected = self.expected.pop((w, uid))
            case = self.roster[uid]
            _check(all(row[k] == case[k] for k in ("corpus", "group")), "Roster linkage")
            _shape(row, case["phi"])
            _check(
                _stamp([_projected(row, "drafts", i) for i in range(6)]) == expected["drafts"]
                and all(_bit(row[k], expected[k]) for k in ("unique3", "unique6"))
                and _encode(_projected(row, "perturbation")) == _encode(expected["perturbation"]),
                "Writer slots",
            )
            _check(_stamp({k: row[k] for k in FIELDS}) == expected["forecast"], "Forecast transfer")
            for model in READERS:
                _check(_stamp(_reader_cells(row, model)) == expected[model], "Reader slots")
            # The join may only add reference metadata to the sealed projection.
            del row["label"]
            if case["corpus"] == "stints":
                del row["family"]
            projection.update(_encode(row) + b"\n")
            self.counts["writer_rows"] += 1
        _check(not self.expected, "Missing joined rows")
        _check(projection.hexdigest() == self.seal["projection"]["decisions"], "Projection receipt")

    def run(self):
        used = set()
        for model in (*WRITERS, *READERS):
            ids = _identities(self.roster, model, used)
            if model in WRITERS:
                self._writer(model, ids)
            else:
                self._reader(model, ids)
        self._controls()
        self._joined()
        return dict(self.counts)


def audit(public, private):
    """Only counts or a static failure category can leave this function."""
    try:
        return _Recount(public, private).run()
    except Mismatch:
        raise
    except Exception:
        raise Mismatch("Missing or malformed scored inputs") from None


def main():
    public = Path(__file__).resolve().parents[1]
    try:
        counts = audit(public, public.parents[1] / "artifacts/reviewer/expansion/private")
    except Mismatch as exc:
        raise SystemExit(f"Raw recount failed. {exc}") from None
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
