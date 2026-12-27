"""Local engineering check for the production handoff. All data here are invented."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def stage():
    src = Path("studies/drafts").resolve()
    assert src.is_dir()
    with TemporaryDirectory() as t:
        copy = Path(t) / "studies/drafts"
        copy.mkdir(parents=True)
        for file in list(src.glob("*.py")) + [
            src / x
            for x in ["uv.lock", "models.json", "protocol.md", "intake.json", "source_links.json"]
        ]:
            shutil.copyfile(file, copy / file.name)
        for name in ["checksums", "reference"]:
            shutil.copytree(src / name, copy / name)
        shutil.copyfile(__file__, copy / "rehearse.py")
        run = subprocess.run(
            [sys.executable, "rehearse.py", "--child"],
            check=False,
            cwd=copy,
            capture_output=True,
            text=True,
            env=dict(os.environ, FLUORO_FIXTURE_ROOT=str(copy)),
        )
        if run.returncode:
            print(run.stderr[-1400:])
            raise SystemExit(1)
        print("PASS", run.stdout.splitlines()[-1])


def child():
    import figures
    import seal
    from common import (
        BASE,
        HERE,
        MODELS,
        TASKS,
        TINY,
        N,
        digest,
        encode,
        json_read,
        lines,
        put,
        sha,
    )
    from formatting import delivery
    from prompts import parse
    from roster import COHORT, PUBLIC, ROOT, SEAL

    assert "artifacts/reviewer/drafts" in str(BASE) and not BASE.exists()
    if (
        "FLUORO_FIXTURE_ROOT" not in os.environ
        or Path(os.environ["FLUORO_FIXTURE_ROOT"]).resolve() != HERE
    ):
        raise ValueError("Needs a fresh fixture")
    put(SEAL, {"scope": "synthetic only"})
    seal.check = lambda: digest(SEAL)
    import pilot
    import replay
    import size_and_choose as choose

    d = json_read(HERE / "intake.json")
    for t in TASKS:
        rows = []
        keys = []
        for i in range(N):
            key = f"invented-{t}-{i}"
            text = f"Two fictional characters in town {i} ({t})."
            rows.append(
                {
                    "id": key,
                    "group": "cg-" + key,
                    "task": text,
                    "task_sha256": sha(text),
                    "uri": str(i),
                }
            )
            keys.append({"id": key, "label": i % 2})
        path = f"{COHORT}/{t}.jsonl"
        lines(BASE / "inputs" / path, rows)
        lines(BASE / "keys" / path, keys)
        lines(
            HERE / "rosters" / path,
            [{k: r[k] for k in ["id", "group", "task_sha256"]} for r in rows],
        )
        lines(
            HERE / "rosters" / "future" / (t + ".jsonl"),
            [{"id": f"reserve-{t}-{i}", "group": f"synth-{t}-{i}"} for i in range(4000)],
        )
        d["splits"][path] = {
            "inputs_sha256": digest(BASE / "inputs" / path),
            "keys_sha256": digest(BASE / "keys" / path),
        }
    (HERE / "intake.json").write_text(encode(d))
    environment = {"ac": True, "free_disk": 10**12, "swapout_pages": 0}
    pilot.power = lambda: environment
    pilot.render = lambda *_: [11, 22]
    observed = []

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = Path(os.fsdecode(args[0])).resolve()
            if (BASE / "keys") in p.parents:
                observed.append(p.name)
                assert len(observed) <= 4
                assert (PUBLIC / "sizes.json").is_file() and (ROOT / "label-access.json").is_file()
                assert all((PUBLIC / f"{t}.proposed.jsonl").is_file() for t in TASKS)

    sys.addaudithook(guard)

    class Fake:
        def __init__(self, name):
            self.name = name
            self.info = {
                "load_s": 0.02,
                "model": name,
                "system": "synthetic",
                "python": "3.12",
                "libs": {},
                "device": {},
                "stop": [0],
            }
            self.stop = {0}
            self.tok = SimpleNamespace(decode=lambda out, **kw: bytes(out).decode())

        def batch(self, uid, req, writer, cold):
            i = int(uid.split("-")[-1])
            out = {
                "id": uid,
                "model": self.name,
                "wall_s": 0.03,
                "parallel_decode": not writer and not cold,
                "time": "fixture",
                "prefix_tokens": 0,
                "metal_peak": 11 * 1024**3,
                "prefill_s": 0.003,
                "calls": {},
                "request_order": [k for k, _, _ in req],
            }
            for k, msg, rng in req:
                verdict = ["YES", "NO"][rng % 2]
                text = "It is a test.\nVERDICT " + verdict
                fail = writer and i == 36 and k == "w1"
                if i == 5 and writer:
                    text = "VERDICT " + verdict + "\nIt is a test."
                attempts = []
                for j in range(2 if fail else 1):
                    if fail:
                        text = "INVALID"
                    if j:
                        from prompts import repair

                        msg = repair(text)
                    attempts.append(
                        {
                            "text": text,
                            "message": msg,
                            "answer": parse(text, writer),
                            "output_ids": [*text.encode(), 0],
                            "seed": rng,
                            "input_hash": sha(encode([11, 22])),
                            "input_tokens": 2,
                            "cached_tokens": 0,
                            "output_tokens": len(text) + 1,
                            "eos": True,
                            "sample": writer and j == 0,
                            "wall_s": 0.002,
                            "first_s": 0.001,
                        }
                    )
                out["calls"][k] = dict(attempts=attempts, **delivery(attempts, writer))
            return out

    sys.modules["engine"] = SimpleNamespace(Engine=Fake, technical=lambda c: c)
    ROOT.mkdir(parents=True)
    draw = figures.draw
    figures.draw = lambda out, data, tables, rows, lock: draw(
        out, {**data, "fixture": True}, tables, rows, lock
    )
    for phase, start, end in [("tiny", 0, TINY), ("rest", TINY, N), ("pooled", 0, N)]:
        for role in ("pooled",) if phase == "pooled" else MODELS:
            pilot.worker(role, start, end, phase)
        check = pilot.validate(phase)
        assert not check["review_required"]
        put(PUBLIC / f"{phase}.json", check)
        if phase == "rest":
            choose.create_sizes()
            assert not observed
            choose.choose()
            assert len(observed) == 4
            (BASE / "keys").rename(BASE / "invented-references-outside-replay")
    replay.replay()
    # Replay with neither reference keys nor any model.
    replay.replay()
    assert not (BASE / "keys").exists()
    from public_review import verify_compute, verify_task

    for task in TASKS:
        verify_task(task)
    verify_compute(json_read(PUBLIC / "technical.json"))
    assert json_read(PUBLIC / "technical.json")["all"]["failed"] == 2
    assert len(json_read(PUBLIC / "outputs.sha256.json")) == 1930
    print(
        "384 synthetic tasks, injected writer failures, early label-open guard, 1930 batch hashes, two label-free replays including graphics, public recount and cost checks"
    )


if __name__ == "__main__":
    child() if "--child" in sys.argv else stage()
