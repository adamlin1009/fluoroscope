"""Offline rehearsal from opaque requests to both final estimators, with injected failures.

Uses an invented tokenizer, backend and data directory. No study tasks, keys or services.
"""

from pathlib import Path
from copy import deepcopy
import sys
import os

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import acquire
import commitment
import prejoin
import scheduling
import forecast
import exp_device
import release
import estimate
from binding import NAMES, ALL, W
from common import digest, json_read, lines, put
from slot_wire import fingerprint, END
from trace_account import price


class ToyToken:
    def __len__(self):
        return 200000

    def encode(self, text, **kwargs):
        if text == "YES":
            return [61, 62]
        if text == "NO":
            return [63]
        return [300 + ord(c) for c in text]

    def decode(self, tokens, **kwargs):
        if tokens == [61]:
            return "Y"
        if tokens == [62]:
            return "ES"
        if tokens == [63]:
            return "NO"
        return "".join(chr(i - 300) for i in tokens)

    def apply_chat_template(self, turns, **kwargs):
        return self.encode(turns[0]["content"])


class Toy:
    def __init__(self, model):
        self.model = model
        self.llm = self

    def reset_prefix_cache(self):
        return True

    def generate(self, requests):
        out = []
        for q in requests:
            tok = ToyToken()
            meta = dict(cached=0, seconds=0.1, clock="service")
            if "allowed" in q:
                response = q["allowed"][:1] if len(q["allowed"]) == 1 else [61]
            else:
                rendered = tok.decode(q["ids"])
                draw = q["seed"] if q["sample"] else (sum(q["ids"]) + len(self.model))
                bad = "Invalid format" in rendered or draw % 13 == 0
                reason = f"Observation {draw % 7}."
                verdict = "YES" if draw % 2 else "NO"
                reply = "Invalid format" if bad else reason + "\nVERDICT " + verdict
                response = tok.encode(reply) + END[self.model][:1]
                if q["sample"]:
                    meta.update(logp=[-0.1] * len(response))
            out.append((response, meta))
        return out, dict(seconds=0.3, count=len(out))


STRESS = os.environ.get("FLUOROSCOPE_INVENTED_SCALE") == "1"
SIZES = (
    {"tabfact": 200, "boolq": 200, "semtab": 42, "ruletaker": 200, "scitail": 123, "stints": 80}
    if STRESS
    else dict.fromkeys(ALL, 8)
)


def fake_roster(tmp_path):
    data = []
    pairs = {}
    answers = []
    for c in ALL:
        refs = []
        for j in range(SIZES[c]):
            g = c + "-fake-" + str(j)
            for p, role in enumerate(("anchor", "flip", "sham") if c == "stints" else ["single"]):
                uid = g + "-" + str(p)
                value = int((j + p) % 2)
                phi = j % 4 == 0
                task = f"Image {j}, position {p} in {c}.\n\nQuestion: Is this an invented case?"
                data.append(dict(id=uid, group=g, task=task, corpus=c, phi=phi))
                if c == "stints":
                    if p == 0:
                        pairs[g] = dict(anchor=uid, phi=phi)
                    answers.append(
                        dict(
                            group=g,
                            id=uid,
                            role=role,
                            label=value,
                            family=("sum", "wins", "count", "spread", "best")[j % 5],
                        )
                    )
                refs.append(dict(id=uid, label=value))
        lines(tmp_path / "keys" / (c + ".jsonl"), [*refs, dict(id="unused", label=None)])
    lines(tmp_path / "keys/stints_pairs.jsonl", answers)
    return data, pairs


def sandbox(monkeypatch, t):
    data, routes = fake_roster(t)
    proof = t / "public"
    manifest = t / "manifests"
    schedules = t / "roster"
    join = t / "join"

    def folder(part, m):
        return t / "raw" / part / m

    for mod, items in (
        (
            prejoin,
            dict(
                PUBLIC=proof,
                OUTPUT=t / "projection",
                JOINT=proof / "joint.json",
                tokenizer=lambda m: ToyToken(),
            ),
        ),
        (
            release,
            dict(
                PUBLIC=proof,
                WORK=t,
                DECISION=proof / "audit.md",
                JOIN=join,
                JOIN_FILE=join / "release.json",
            ),
        ),
        (scheduling, dict(MAN=manifest, POP=schedules, population=lambda: (data, routes))),
        (acquire, dict(folder=folder, tokenizer=lambda m: ToyToken())),
        (
            forecast,
            dict(
                folder=folder,
                FORECAST=t / "pre",
                PROOF=proof / "forecasts.json",
                population=lambda: (data, routes),
            ),
        ),
        (commitment, dict(WORK=t, published=lambda path: digest(path))),
    ):
        for name, value in items.items():
            monkeypatch.setattr(mod, name, value)
    ids, _ = scheduling.construct_ids(data)
    monkeypatch.setattr(scheduling, "ids", lambda m: ids[m])
    put(schedules / "links.json", [["boolq-fake-0", "boolq-fake-1"]])
    put(manifest / "scheduling.json", scheduling.receipt())
    env = {"invented": True}
    spec = dict(
        references=commitment.references(), environment=dict.fromkeys(NAMES, fingerprint(env))
    )
    monkeypatch.setattr(commitment, "verify", lambda online=True: spec)
    return env, folder


def pretend_job(m, part, env, folder):
    pkt = acquire.prepare(part, m)
    job, rows, _ = pkt
    root = folder(part, m)
    put(root / "job.json", job)

    def maker():
        return (Toy(m), ToyToken())

    raw = root / "cloud"
    packets = exp_device.checkpointed(job, rows, raw, maker, lambda: None, 1e12)
    assert exp_device.checkpointed(job, rows, raw, None, None, 1e12) == packets
    note = dict(
        env=env,
        elapsed_s=1.0,
        startup_s=0.2,
        loaded_s=0.3,
        finished="mock",
        gpu_peak=0,
        complete=True,
        blocks=[digest(raw / f"block-{i:03}.json.gz") for i in range(len(packets))],
    )
    with pytest.raises(ValueError):
        acquire.accept(part, m, job, rows, note, packets[:-1])
    acquire.accept(part, m, job, rows, note, packets)
    put(
        root / "reread.json",
        dict(
            verified=digest(root / "complete.json"),
            job=fingerprint(job),
            files=len(packets),
            bytes=sum(map(len, packets)),
        ),
    )
    acquire.verify_completed(part, m, pkt)
    return note


def test_all(monkeypatch, tmp_path):
    env, folder = sandbox(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError):
        acquire.prepare("evaluation", "gemma")
    for w in W:
        pretend_job(w, "evaluation", env, folder)
    with pytest.raises(FileNotFoundError):
        acquire.prepare("probe", "qwen")
    assert forecast.run() == forecast.check()
    for part, m in prejoin.TASKS:
        if part == "probe" or m not in W:
            pretend_job(m, part, env, folder)
    with pytest.raises(FileNotFoundError):
        release.join()
    assert not (release.JOIN / "opening.json").exists()
    assert prejoin.seal() == prejoin.verify()
    a = prejoin.PUBLIC / "technical.json"
    summary = json_read(a)
    assert summary["over_one_percent"]
    for m in ("llama", "gemma", "mistral"):
        info = summary["work"]["evaluation_" + m]
        assert (
            info["checks"]["verified_anchor"] + info["checks"].get("anchor_missing", 0)
            == SIZES["stints"]
        )
        assert info["book"]["attempts"]["forced1"] > 0
        for key, mult in [("technical_repeat", 1), ("fixed", 2)]:
            cell = info["by_task"]["stints/" + key]
            assert cell.get("chains", 0) + cell.get("skipped", 0) == SIZES["stints"] * mult
    release.DECISION.write_text("Proceed with the full unchanged roster.")
    with pytest.raises(ValueError):
        release.join()
    assert not (release.JOIN / "opening.json").exists()
    release.DECISION.write_text(
        "Proceed with the full unchanged roster.\n"
        + digest(a)
        + "\n"
        + digest(prejoin.JOINT)
        + "\n"
        + "\n".join(summary["over_one_percent"])
    )
    txt = release.DECISION.read_text()
    release.DECISION.write_text("Do not release. Denied.\n" + txt)
    with pytest.raises(ValueError):
        release.join()
    release.DECISION.write_text(txt)
    path = folder("evaluation", "qwen") / "block-000.json.gz"
    earlier = path.read_bytes()
    path.write_bytes(b"a" + earlier[1:])
    with pytest.raises(ValueError, match="Raw bank changed"):
        release.join()
    assert not (release.JOIN / "opening.json").exists()
    path.write_bytes(earlier)
    assert release.join() == release.join()
    inputs = release.analysis_inputs()
    test_rows = [{k: v for k, v in r.items() if k not in ("label", "family")} for r in inputs[0]]
    with pytest.raises(ValueError):
        prejoin.validate_shapes(
            [{**test_rows[0], "perturbation": 9}] + test_rows[1:], {r["id"]: r for r in inputs[1]}
        )
    reports, audits, hist = estimate.compute(inputs, reps=10000 if STRESS else 60)
    assert set(hist) == set(ALL) - {"stints"}
    assert audits["cost"]["checked"] > 100
    assert audits["routing"]["checks"] > 100
    assert audits["panel"]["locked_roster_checked"]
    outputs = estimate.write_aggregates(reports, audits, (tmp_path / "x", tmp_path / "v"))
    assert outputs == estimate.write_aggregates(reports, audits, (tmp_path / "x", tmp_path / "v"))
    d = prejoin.OUTPUT / "decisions.jsonl"
    d.write_bytes(d.read_bytes()[1:])
    with pytest.raises(ValueError):
        release.analysis_inputs()


def test_bad_wave():
    block = dict(
        waves=[dict(seconds=0.01, count=1, kind="first")],
        entries=[dict(calls=dict(a=dict(attempts=[dict(seconds=1.0)], extra=[])))],
    )
    assert price([block])["attempts"] == {"first": 1}
    for k, v in (("count", True), ("count", 2), ("seconds", -1), ("seconds", float("nan"))):
        x = deepcopy(block)
        x["waves"][0][k] = v
        with pytest.raises(ValueError):
            price([x])
