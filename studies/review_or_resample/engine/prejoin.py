"""Project all natural, recovered and fixed-advice banks without opening any keys."""

from collections import Counter, defaultdict
import math

import acquire
from binding import X, NAMES, W, BASE_PANEL, READERS, must, tokenizer
from common import lines, put, digest, json_read, now, sha
import commitment
import forecast
import scheduling as schedule
from trace_account import add_reader, build_writer, BlindAudit, price, signature
from slot_wire import fingerprint, encode_prompt
from prompts import content

OUTPUT = schedule.BANK / "projection"
PUBLIC = X / "predictions"
JOINT = PUBLIC / "joint.json"
TABLES = ("decisions", "frozen", "recovered", "blind", "blind_recovered")
TASKS = [("evaluation", m) for m in NAMES] + [("probe", w) for w in W]


def committed_files():
    return {k: digest(OUTPUT / (k + ".jsonl")) for k in TABLES}


def trace_receipts(study):
    result = {}
    for part, m in TASKS:
        root = acquire.folder(part, m)
        key = part + "_" + m
        note, job, verified, reread = [
            json_read(root / (k + ".json")) for k in ("complete", "job", "verified", "reread")
        ]
        must(job["study"] == study and job["part"] == part and job["model"] == m, "job linkage")
        must(
            note["complete"]
            and fingerprint(job) == verified["job"] == reread["job"]
            and verified["receipt"] == reread["verified"] == digest(root / "complete.json")
            and verified["inputs"] == job["input_hash"]
            and reread["files"] == len(note["blocks"]),
            "unverified job",
        )
        actual = sorted(root.glob("block-*.json.gz"))
        paths = [root / f"block-{i:03}.json.gz" for i in range(len(note["blocks"]))]
        must(
            actual == paths
            and sum(f.stat().st_size for f in paths) == reread["bytes"]
            and [digest(f) for f in paths] == note["blocks"],
            "Raw bank changed",
        )
        result[key] = dict(
            files={
                k: digest(root / (k + ".json")) for k in ("complete", "job", "verified", "reread")
            },
            blocks=reread["files"],
            bytes=reread["bytes"],
            event_count=verified["event_count"],
            items=verified["items"],
            worker_last_s=note["elapsed_s"],
            gpu_last_peak=note["gpu_peak"],
            loaded_last_s=note["loaded_s"],
            first_setup_last_s=note["startup_s"],
            environment=fingerprint(note["env"]),
            finished=note["finished"],
        )
    return result


def measure(part, m):
    return BlindAudit(m, price(acquire.blocks(part, m)))


def writers(index, report):
    rows = {}
    anchor_text = {}
    for w in W:
        scored = forecast.scored(w)
        probe = measure("probe", w)
        altered = {}
        for uid, calls in schedule.entries("probe", w):
            must(set(calls) == {"perturbed"}, "Separate sensitivity request")
            altered[uid] = probe.record(index[uid]["corpus"], "perturbed", calls["perturbed"])
        report["probe_" + w] = probe.release()
        main = measure("evaluation", w)
        for uid, calls in schedule.entries("evaluation", w):
            case = index[uid]
            chain = [calls[f"w{i}"] for i in range(6)]
            obs = [main.record(case["corpus"], f"w{j}", c) for j, c in enumerate(chain)]
            score = scored.pop(uid)
            features, confidence = forecast.only_three(case["task"], calls)
            must(
                confidence == score["confidence"] and (score["pred"] is None) == (features is None),
                "Score source no longer matches",
            )
            if case["corpus"] == "stints" and w == "qwen":
                anchor_text[uid] = calls["w0"]["delivered"]
            row = build_writer(case, w, obs, score, altered.pop(uid))
            row["unique3"] = len({r.text_digest for r in obs[:3]}) if features is not None else None
            row["unique6"] = (
                len({r.text_digest for r in obs}) if None not in row["drafts"] else None
            )
            rows[w, uid] = row
        must(not scored and not altered, "extra forecasts or probes")
        report["evaluation_" + w] = main.release()
    must(len(rows) == 2 * len(index), "paired input coverage")
    return rows, anchor_text


def assert_anchor(tok, case, anchor_uid, text, calls, by_slot):
    """Recreate the anonymous advice request independently of normal packet rendering."""
    src = schedule.ADDITIONAL
    target = ("qwen", 0)
    must(src in by_slot and target in by_slot, "missing verification slots")
    duplicate = case["id"] == anchor_uid
    required = [src, target] if duplicate else [src]
    for tag in required:
        key = by_slot[tag]
        if text is None:
            must(key not in calls, "Review on missing anchor")
        else:
            actual = calls[key]["attempts"][0]
            expected = encode_prompt(tok, content(case["task"], advice=(text,)))
            must(actual["input_hash"] == fingerprint(expected), "Anchor advice or source changed")
    if text is not None and duplicate:
        must(
            signature(calls[by_slot[src]]) == signature(calls[by_slot[target]]),
            "Repeated anchor tokens differ",
        )
    # Only the original call can count on an anchor.
    return target if duplicate else src


def readers(index, routes, rows, anchor_text, report):
    controls = defaultdict(list)
    for m in READERS:
        tok = tokenizer(m)
        audit = measure("evaluation", m)
        for uid, calls in schedule.entries("evaluation", m):
            c = index[uid]
            mapping = {s: f"a{i}" for i, s in enumerate(schedule.slots(c, routes, m))}
            obs = {"blind": audit.record(c["corpus"], "blind", calls["blind"])}
            for slot, key in mapping.items():
                repeat = slot == schedule.ADDITIONAL and routes[c["group"]]["anchor"] == uid
                obs[slot] = audit.record(c["corpus"], slot, calls.get(key), tech_repeat=repeat)
            must(set(calls) <= {"blind", *mapping.values()}, "unknown request")
            for w in W:
                add_reader(rows[w, uid], m, obs, c["phi"])
            if c["corpus"] == "stints" and m in BASE_PANEL:
                home = routes[c["group"]]["anchor"]
                text = anchor_text[home]
                selected = assert_anchor(tok, c, home, text, calls, mapping)
                if home == uid:
                    audit.checks["anchor_missing" if text is None else "verified_anchor"] += 1
                controls[uid].append(obs[selected])
        report["evaluation_" + m] = audit.release()
    return controls


def intervention_tables(index, routes, rows, anchor_text, controls):
    tables = {k: [] for k in TABLES if k != "decisions"}
    must(
        set(controls) == {r["id"] for r in index.values() if r["corpus"] == "stints"},
        "World coverage",
    )
    for uid, obs in sorted(controls.items()):
        home = routes[index[uid]["group"]]["anchor"]
        t = anchor_text[home]
        label_free_hash = None if t is None else sha(t)
        must(len(obs) == 3, "Partial synthetic panel")
        for name, mode in (("frozen", "natural"), ("recovered", "second")):
            votes = [getattr(v, mode) for v in obs]
            must(t is not None or votes == [None] * 3, "Control without draft")
            tables[name].append(dict(id=uid, advice_hash=label_free_hash, votes=votes))
        for key in ("blind", "blind_recovered"):
            tables[key].append(dict(id=uid, advice_hash=sha(""), votes=rows["qwen", uid][key]))
    return tables


def coverage(rows):
    """No agreement with a reference is computed in this file."""
    out = defaultdict(Counter)
    for r in rows:
        d = out[r["corpus"] + "/" + r["writer"]]
        d["n"] += 1
        for j in (3, 6):
            writer_ok = None not in r["drafts"][:j]
            if writer_ok:
                d[f"valid_{j}"] += 1
                d[f"unique_{j}_" + str(r["unique" + str(j)])] += 1
            for k in ("reads", "recovered"):
                if not (writer_ok and all(None not in a[:j] for a in r[k])):
                    d[f"incomplete_{k}_{j}"] += 1
        if r["pred"] is not None:
            d["eligible"] += 1
            d["confidence_missing"] += int(r["confidence"] is None)
    return dict(out)


def validate_shapes(rows, ordered):
    """Exercise every structural validator on the unlabelled projection with constant fake bits."""
    from studies.review_value.evaluation.schema import _grid, validate
    from studies.review_or_resample import analysis, policy_cost

    must(
        len(rows) == 2 * len(ordered) and all("label" not in r and "family" not in r for r in rows),
        "Hidden fields in projection",
    )
    censored = []
    for r in rows:
        c = ordered[r["id"]]
        must(
            (r["group"], r["corpus"], r["fourth"] is not None)
            == (c["group"], c["corpus"], c["phi"]),
            "Roster drift",
        )
        _grid(r, "perturbation", ())
        for n in (3, 6):
            flag = r["unique" + str(n)]
            must(
                (flag is None and None in r["drafts"][:n])
                or (None not in r["drafts"][:n] and type(flag) is int and 1 <= flag <= n),
                "Distinct slot count",
            )
        censored.append(dict(r, label=0, family="unknown"))
    validate(censored)
    for c in sorted({r["corpus"] for r in rows}):
        for w in W:
            policy_cost._bank([r for r in rows if r["corpus"] == c and r["writer"] == w])
    _, extended = analysis._validate(censored)
    must(extended, "No recovery fields")


def project():
    data, routes = schedule.population()
    index = {r["id"]: r for r in data}
    report = {}
    rows, anchor_text = writers(index, report)
    controls = readers(index, routes, rows, anchor_text, report)
    tables = intervention_tables(index, routes, rows, anchor_text, controls)
    tables["decisions"] = [r for _, r in sorted(rows.items())]
    validate_shapes(tables["decisions"], index)
    counts = coverage(tables["decisions"])
    for k, t in tables.items():
        lines(OUTPUT / (k + ".jsonl"), t)
    must(set(report) == {p + "_" + m for p, m in TASKS}, "Missing jobs")
    summary = dict(
        work=report,
        coverage=counts,
        over_one_percent=sorted(
            k for k, d in counts.items() if d["incomplete_reads_6"] > 0.01 * d["n"]
        ),
        totals=dict(
            calls=sum(v["totals"]["calls"] for v in report.values()),
            hot_usd=math.fsum(v["totals"]["usd"] for v in report.values()),
        ),
    )
    put(PUBLIC / "technical.json", summary)
    return summary


def seal():
    check = commitment.verify()
    commitment.published(forecast.PROOF)
    must(forecast.check()["study"] == fingerprint(check), "Forecast study differs")
    proof = trace_receipts(fingerprint(check))
    if JOINT.exists():
        return verify()
    for part, m in TASKS:
        acquire.verify_completed(part, m)
    for w in W:
        forecast.compare(forecast.scored(w), forecast.application(forecast.derived(w), True))
    summary = project()
    for k, b in proof.items():
        work = summary["work"][k]
        must(
            b["event_count"]
            == {
                stage: work["book"]["attempts"].get(stage, 0)
                for stage in ("first", "retry", "forced0", "forced1")
            },
            "Attempt mismatch",
        )
    receipt = dict(
        study=fingerprint(check),
        created=now(),
        forecasts=digest(forecast.PROOF),
        technical=digest(PUBLIC / "technical.json"),
        trace=proof,
        projection=committed_files(),
    )
    put(JOINT, receipt)
    print("High missingness, review before release", summary["over_one_percent"])
    return receipt


def verify(online=True):
    spec = commitment.verify(online)
    if online:
        commitment.published(forecast.PROOF)
        commitment.published(JOINT)
    obj = json_read(JOINT)
    must(
        obj["study"] == fingerprint(spec)
        and obj["forecasts"] == digest(forecast.PROOF)
        and obj["technical"] == digest(PUBLIC / "technical.json")
        and obj["trace"] == trace_receipts(fingerprint(spec))
        and obj["projection"] == committed_files(),
        "Changed joint seal",
    )
    forecast.check()
    return obj


if __name__ == "__main__":
    print("Joint receipt", fingerprint(seal()))
