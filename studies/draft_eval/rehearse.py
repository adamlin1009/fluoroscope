"""Offline invented data, four simulated workers, real request, recovery, score and release code.

All test files live in a new temporary directory. No network, credentials,
language model, evaluation source or real reference file is used.
"""

from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import gzip
import io
import json

from study import MODELS, HERE, SIZES, must
from common import sha, put, lines, digest, records, json_read
import budget
import freeze
import collect
import projection
import join
import seal_predictions as seal
import diagnostics
import device
import wire


class FixtureTokenizer:
    def apply_chat_template(self, chat, **kwargs):
        return [500 + x for x in chat[0]["content"].encode()]

    def decode(self, ids, **kwargs):
        return bytes(x - 500 for x in ids).decode()


class FixtureModel:
    def __init__(self, name):
        self.name = name
        self.llm = self

    def reset_prefix_cache(self):
        pass

    def generate(self, requests):
        rows = []
        for q in requests:
            text = FixtureTokenizer().decode(q["ids"])
            # Copy the same answer for identical greedy prompts. Writer draws use separate seeds.
            number = int(sha(self.name + text + str(q["seed"] if q["sample"] else ""))[:8], 16)
            verdict = "YES" if number % 2 else "NO"
            base = "Reason " + str(number % 3) + "."
            if "Unrecoverable" in text or number % 53 == 0:
                s = "Unrecoverable"
            elif number % 17 == 0:
                s = "No explicit marker."
            elif number % 11 == 0:
                s = base + " VERDICT " + verdict
            elif number % 59 == 0:
                s = "VERDICT NO\nVERDICT **YES**"
            else:
                s = base + "\nVERDICT " + verdict
            ids = [500 + x for x in s.encode()] + [wire.END[self.name][-1]]
            rows.append((ids, dict(clock="service", seconds=0.1 + (number % 7) / 100, cached=1)))
        return rows, dict(seconds=0.2, count=len(requests))


class FixtureFunction:
    def __init__(self, dst, env):
        self.dst = dst
        self.env = env
        self.invocations = 0

    def with_options(self, **kw):
        return self

    def remote(self, payload, stop):
        self.invocations += 1
        data = json.loads(gzip.decompress(payload))
        job = data["job"]
        name = job["model"]
        rows = data["inputs"]
        wire.verify_wire(rows, "evaluation", name)
        must(
            job["input_hash"] == wire.fingerprint(rows)
            and job["environment"] == wire.fingerprint(self.env),
            "Bad fake job",
        )
        path = self.dst / name

        def start():
            return FixtureModel(name), FixtureTokenizer()

        def interrupt():
            raise InterruptedError

        try:
            device.checkpointed(job, rows, path, start, interrupt, stop)
        except InterruptedError:
            pass
        previous = digest(path / "block-000.json.gz")
        b = device.checkpointed(job, rows, path, start, lambda: None, stop)
        must(previous == sha(b[0]), "Restart changed first block")
        return dict(
            env=self.env,
            loaded_s=0.25,
            startup_s=0.4,
            elapsed_s=5.0,
            gpu_peak=10,
            blocks=[sha(blob) for blob in b],
            complete=True,
        ), b


def simulate(root, sizes):
    p = root / "metadata"
    private = root / "private"
    preds = root / "predictions"
    signed = root / "joined"
    results = root / "results"
    sealed = root / "frozen.json"
    rows = {}
    names = {}
    split = {}
    for t, n in sizes.items():
        rows[t] = [
            {"id": f"i-{t}-{i}", "task": f"Invented item {i} for {t}.", "group": f"g-{t}-{i}"}
            for i in range(n)
        ]
        lines(p / (t + ".proposed.jsonl"), rows[t])
        names[t] = digest(p / (t + ".proposed.jsonl"))
        bank = "future/" + t + ".jsonl"
        key = root / "keys" / bank
        lines(
            key,
            [dict(id=r["id"], label=i % 2) for i, r in enumerate(rows[t])]
            + [{"outside": "do not read"}],
        )
        split[bank] = {"keys_sha256": digest(key)}
    put(p / "intake.json", dict(splits=split))
    put(p / "source_links.json", [{"left": "g-tabfact-1", "right": "g-tabfact-2"}])
    put(p / "sizes.json", dict(results={t: dict(plan=dict(pilot_rms_upper=0.15)) for t in sizes}))
    put(p / "manifest.json", dict(synthetic=True))
    specs = {m: dict(revision="fictional") for m in MODELS}
    for name in MODELS:
        put(private / "cache" / (name + ".json"), specs[name])
    env = {"gpu": "invented L40S counter"}
    locked = dict(
        image="test", environment={k: wire.fingerprint(env) for k in MODELS}, rosters=names
    )
    put(sealed, locked)
    fn = FixtureFunction(root / "remote", env)
    opened = []

    def local_sources(part):
        must(part == "evaluation", "No pilot")
        return rows

    def git_fixture(cmd, *args):
        return "fake-commit"

    def local_records(f):
        if "keys" in f.parts:
            must(f.parent == root / "keys/future", "Bad fixture path")
            opened.append(f.name)
        return records(f)

    def refuse():
        try:
            join.open_both()
        except (ValueError, FileNotFoundError, RuntimeError):
            must(not opened, "Early reference leak")
        else:
            raise AssertionError("Premature access allowed")

    def receipts(paths):
        must(all(f.is_file() for f in paths), "Uncommitted outputs")

    with ExitStack() as st:

        def alter(module, **params):
            st.enter_context(patch.multiple(module, **params))

        alter(freeze, verify=lambda: locked)
        alter(budget, LEDGER=root / "cost")
        alter(
            collect,
            local_tok=lambda m: FixtureTokenizer(),
            models=lambda: specs,
            P=p,
            WORK=root,
            sources=local_sources,
        )
        alter(projection, PRIVATE=private / "evaluation", sources=local_sources)
        alter(diagnostics, HERE=root, WORK=root)
        alter(
            seal,
            WORK=root,
            P=p,
            SIZES=sizes,
            FROZEN=sealed,
            verify=lambda: locked,
            committed=receipts,
            git=git_fixture,
            STAGE=preds / "checks.json",
            FORMATS=preds / "format-audit.json",
            REVIEW=preds / "decision.json",
            JOINT=preds / "joint.json",
        )
        alter(
            join,
            BASE=root,
            PILOT=p,
            P=p,
            PRIVATE=signed,
            SIZES=sizes,
            RESULTS=results,
            TIME=signed / "access.json",
            SEAL=signed / "joined.json",
            git=git_fixture,
            FROZEN=sealed,
            JOINT=seal.JOINT,
            sources=local_sources,
            records=local_records,
        )
        collect.load.cache_clear()
        for m in MODELS:
            collect.dispatch("evaluation", m, 600, "synthetic", fn, "test")
            refuse()
        # A crash after durable return can leave no final marker.
        (collect.folder("evaluation", "gemma") / "complete.json").unlink()
        collect.dispatch("evaluation", "gemma", 600, "synthetic", fn, "test")
        must(fn.invocations == 4, "Reissued complete job")
        seal.inspect()
        refuse()
        seal.sign(
            digest(seal.STAGE), "Invented mixed missingness and failures", "Synthetic failures only"
        )
        if sum(sizes.values()) < 100:
            seal.JOINT.unlink()
            refuse()
            seal.sign(
                digest(seal.STAGE),
                "Invented mixed missingness and failures",
                "Synthetic failures only",
            )
            seal.sign(
                digest(seal.STAGE),
                "Invented mixed missingness and failures",
                "Synthetic failures only",
            )
        q = projection.paths("boolq")[0]
        clean = q.read_bytes()
        q.write_bytes(clean + b"\n")
        refuse()
        q.write_bytes(clean)
        join.evaluate()
        must(len(opened) == 2, "Wrong number of reference opens")
        join.open_both()
        must(len(opened) == 2, "Replay reopened labels")
        collect.load.cache_clear()
        out = dict(sizes=sizes, passed=True, synthetic_only=True, tasks={})
        for t in sizes:
            report = json_read(results / (t + ".json"))
            must(report["recount"]["verified"] and report["n"] == sizes[t], "Rehearsal failed")
            out["tasks"][t] = dict(
                analysis=digest(results / (t + ".json")),
                complete=report["primary"]["complete"],
                checks=report["recount"],
            )
        return out


def run(sizes):
    with TemporaryDirectory() as path, redirect_stdout(io.StringIO()):
        return simulate(Path(path), sizes)


if __name__ == "__main__":
    receipt = run(SIZES)
    put(HERE / "checks/rehearsal.json", receipt)
    print(receipt)
