"""Offline synthetic pilot, study receipts, interrupted jobs and scale-up gates."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _write_scores(path, keys, first):
    records = []
    for i, key in enumerate(keys):
        margin = first if i == 0 else 1
        records.append(
            json.dumps(
                {
                    "request_id": key,
                    "logp_yes": min(0, margin) - 1,
                    "logp_no": min(0, -margin) - 1,
                    "verdict": "YES" if margin > 0 else "NO",
                    "top_token": 14004 if margin > 0 else 8996,
                }
            )
        )
    path.write_text("\n".join(records) + "\n")


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import crossover
    import crossover_io as io

    def make(pilot=True):
        root = tmp_path / ("pilot" if pilot else "main")
        source = tmp_path / "dummy.py"
        source.write_text("# fixture")
        plan = {
            "study": io.PILOT if pilot else io.STUDY,
            "seeds": [7100] if pilot else list(range(7101, 7107)),
            "order": []
            if pilot
            else [
                ["wish-balanced", "wish-skewed", "mention-balanced", "mention-skewed"]
                for _ in range(6)
            ],
            "revision": "example",
            "model": "synthetic",
            "requests": [str(i) for i in range(80 if pilot else 800)],
            "sources": {str(source): io.sha(source)},
        }
        inputs = root / "inputs"
        jobs = io.jobs(plan)
        for key in ["eval.jsonl", *(job[1] for job in jobs)]:
            path = inputs / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"fixture for {key}")
        # Synthetic token files copy the corresponding fake input bytes.
        plan["inputs"] = io.inventory(inputs)
        plan["tokens"] = dict(plan["inputs"])
        io.write(root / "plan.json", plan)
        pin = io.sha(root / "plan.json")
        job = jobs[0]
        h = SimpleNamespace(
            io=io,
            cli=crossover,
            root=root,
            plan=plan,
            pin=pin,
            job=job,
            source=source,
            calls=[],
            margins={},
            interrupt=False,
        )

        def worker(model, train, ev, stage, seed, *, pilot, device):
            h.calls.append((device, seed))
            if h.interrupt:
                (stage / "partial").write_text("interrupted")
                raise InterruptedError
            summary = {
                "seed": seed,
                "pilot": pilot,
                "device": device,
                "model": plan["model"],
                "revision": plan["revision"],
                "gpu": "NVIDIA L40S" if device == "cuda" else "Apple MPS",
                "losses": [1.0] * (5 if pilot else 50),
                "encoding_sha256": {},
                "adapters": {},
                "initial_sha256": "a" * 64,
                "performance": {
                    "training": {"seconds": 12},
                    "predictions": {"seconds": 3},
                },
            }
            for name, src in (("train", train), ("eval", ev)):
                path = stage / (name + ".ids.jsonl")
                path.write_bytes(src.read_bytes())
                summary["encoding_sha256"][name] = io.sha(path)
            for s in ["final"] if pilot else ["early", "middle", "final"]:
                target = stage / s
                target.mkdir()
                (target / "adapter_config.json").write_text("{}")
                (target / "adapter_model.safetensors").write_text("dummy")
                summary["adapters"][s] = io.inventory(target)
            for name in (
                ["base1", "base8", "single", "predictions"]
                if pilot
                else ["predictions"]
            ):
                _write_scores(
                    stage / (name + ".jsonl"),
                    plan["requests"],
                    h.margins.get((device, name), 1),
                )
            io.write(stage / "summary.json", summary)

        monkeypatch.setitem(
            sys.modules, "crossover_worker", SimpleNamespace(run_fit=worker)
        )
        h.folder = root / "cuda" / job[0]

        def fit(device="cuda"):
            return io.fit(
                tmp_path, inputs, root / device / job[0], plan, pin, job, device
            )

        h.fit = fit
        return h

    return make


def test_fit_resume_and_tamper(study):
    h = study()
    h.interrupt = True
    with pytest.raises(InterruptedError):
        h.fit()
    assert not h.folder.exists()
    (failed,) = h.folder.parent.glob(".partial-*")
    h.interrupt = False
    summary = h.fit()
    assert h.fit() == summary
    assert h.calls == [("cuda", 7100)] * 2 and (failed / "partial").is_file()
    for pin, job in (("bad", h.job), (h.pin, ("other", *h.job[1:]))):
        with pytest.raises(ValueError, match="fit"):
            h.io.verify(h.folder, h.plan, pin, job, "cuda")
    (h.folder / "single.jsonl").write_text("modified")
    with pytest.raises(ValueError, match="fit"):
        h.fit()
    assert len(h.calls) == 2


def test_validate_main(study):
    h = study(False)
    jobs = h.io.jobs(h.plan)
    assert len(set(jobs)) == 24
    assert jobs[-1] == ("5/mention-skewed", "blocks/5/mention-skewed.jsonl", 7106)
    assert set(h.fit()["adapters"]) == {"early", "middle", "final"}
    assert h.fit()["seed"] == 7101
    assert h.calls == [("cuda", 7101)]
    with pytest.raises(ValueError, match="pilot"):
        h.cli.compare(h.root, h.pin)


def test_plan_and_model_integrity(study):
    h = study()
    io = h.io
    assert io.checked(h.root, h.pin) == h.plan
    with pytest.raises(ValueError, match="digest"):
        io.checked(h.root, "wrong")
    io.model_check(h.source.parent, {h.source.name: io.sha(h.source)})
    with pytest.raises(ValueError, match="model"):
        io.model_check(h.source.parent, {"../dummy.py": io.sha(h.source)})
    h.source.write_text("# changed")
    with pytest.raises(ValueError, match="sources"):
        io.checked(h.root, h.pin)
    (h.root / "inputs/eval.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="inputs"):
        io.checked(h.root, h.pin)
    with pytest.raises(ValueError, match="input"):
        h.fit()
    assert not h.calls


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("seed", 1, "identity"),
        ("gpu", "wrong", "GPU"),
        ("losses", [float("nan")] * 5, "trajectory"),
        ("losses", [0.5] * 4, "trajectory"),
        ("adapters", {}, "checkpoints"),
    ],
)
def test_reject_inconsistent_metadata(study, key, value, message):
    h = study()
    meta = h.fit()
    (h.folder / "summary.json").write_text(json.dumps({**meta, key: value}))
    with pytest.raises(ValueError, match=message):
        h.io.validate_fit(h.folder, h.plan, h.job, "cuda")


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("final/adapter_model.safetensors", "Checkpoint"),
        ("train.ids.jsonl", "Token"),
        ("eval.ids.jsonl", "Token"),
        ("base1.jsonl", "predictions"),
    ],
)
def test_reject_modified_payload(study, name, message):
    h = study()
    h.fit()
    (h.folder / name).write_bytes(b"")
    with pytest.raises(ValueError, match=message):
        h.io.validate_fit(h.folder, h.plan, h.job, "cuda")


def test_reject_misaligned_and_nonfinite_predictions(study):
    h = study()
    h.fit()
    path = h.folder / "single.jsonl"
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows[::-1]))
    with pytest.raises(ValueError, match="predictions"):
        h.io.validate_fit(h.folder, h.plan, h.job, "cuda")
    with pytest.raises(ValueError, match="requests"):
        h.cli.compare_scores(path, h.folder / "base1.jsonl")
    rows[0] = json.dumps({**json.loads(rows[0]), "logp_yes": float("nan")})
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="prediction"):
        h.io.validate_fit(h.folder, h.plan, h.job, "cuda")
    with pytest.raises(ValueError, match="Nonfinite"):
        h.cli.compare_scores(path, h.folder / "base1.jsonl")


@pytest.mark.parametrize(("margin", "passed"), [(-1, True), (-1.25, False)])
def test_compare_and_scale_gate(study, margin, passed):
    h = study()
    h.margins.update(
        {("cuda", "base8"): 1.5, ("cuda", "base1"): margin, ("mps", "predictions"): 0}
    )
    for device in ("cuda", "mps"):
        h.fit(device)
    result = h.cli.compare(h.root, h.pin)
    assert result["passed"] is passed
    # 24 fits at ten times 15 seconds per pilot fit.
    assert result["rough_gpu_hours"] == pytest.approx(1)
    assert len(result["checks"]) == 6
    paired = result["checks"]["cuda_base8_vs_base1"]
    assert paired["changed_verdicts"] == 1 and paired["large_flips"] == int(not passed)
    assert paired["max_abs_nats"] == 1.5 - margin
    assert paired["mean_abs_nats"] == pytest.approx((1.5 - margin) / 80)
    assert result["checks"]["mps_predictions_vs_single"]["ties"] == [1, 0]
    assert result["checks"]["mps_vs_cuda_base1"]["changed_verdicts"] == 1
    if not passed:
        with pytest.raises(ValueError, match="pilot"):
            h.cli.prepare(h.root / "not-started", False, result)
    (h.folder / "unknown").touch()
    with pytest.raises(ValueError, match="fit"):
        h.cli.compare(h.root, h.pin)


def test_cloud_payload(study):
    import cloud

    pilot = study()
    payload = cloud.inputs(pilot.root, pilot.plan)
    assert set(payload) == {"train.jsonl", "eval.jsonl"}
    assert payload["train.jsonl"] == b"fixture for train.jsonl"
    pilot.plan["inputs"]["../unexpected"] = pilot.io.sha(pilot.source)
    with pytest.raises(ValueError, match="Unexpected files"):
        cloud.inputs(pilot.root, pilot.plan)

    main = study(False)
    main.plan["pilot_check"] = {"passed": True, "rough_gpu_hours": 7}
    assert len(cloud.inputs(main.root, main.plan)) == 25
    for passed, hours in [(True, 7.01), (False, 1)]:
        main.plan["pilot_check"] = {"passed": passed, "rough_gpu_hours": hours}
        with pytest.raises(ValueError, match="budget"):
            cloud.inputs(main.root, main.plan)
    main.plan["pilot_check"] = {"passed": True, "rough_gpu_hours": 1}
    main.plan["order"][1][0] = "../../unexpected"
    with pytest.raises(ValueError, match="plan"):
        cloud.inputs(main.root, main.plan)


def test_cloud_reject_input_changes(study):
    import cloud

    h = study()
    original = h.root / "inputs" / "eval.jsonl"
    moved = original.rename(h.root / "same-content.jsonl")
    original.symlink_to(moved)
    with pytest.raises(ValueError, match="Input mismatch"):
        cloud.inputs(h.root, h.plan)
    original.unlink()
    original.write_bytes(b"different")
    with pytest.raises(ValueError, match="Input mismatch"):
        cloud.inputs(h.root, h.plan)


@pytest.fixture
def remote(study):
    import cloud

    h = study()
    h.fit()
    h.local = h.root / "download"
    h.dest = h.local / "cuda" / h.job[0]
    h.record = {
        "folder": "attempts/" + "f" * 32,
        "digest": h.io.sha(h.folder / h.io.RECEIPT),
    }
    prefix = f"/{h.pin}/{h.record['folder']}/"
    h.calls.clear()

    def chunks(remote_path):
        assert remote_path.startswith(prefix)
        name = remote_path.removeprefix(prefix)
        h.calls.append(name)
        assert name in h.io.inventory(h.folder)
        raw = (h.folder / name).read_bytes()
        yield raw[:3]
        yield raw[3:]

    volume = SimpleNamespace(read_file=chunks)

    def get():
        cloud.download(volume, h.local, h.plan, h.pin, h.job, h.record)

    h.download = get
    return h


def test_cloud_download_and_resume(remote):
    h = remote
    h.download()
    files = h.io.inventory(h.folder)
    assert h.calls[0] == h.io.RECEIPT
    assert sorted(h.calls) == sorted(files)
    assert h.io.inventory(h.dest) == files
    h.calls.clear()
    h.download()
    assert not h.calls
    h.record["digest"] = "0" * 64
    with pytest.raises(ValueError, match="Different local attempt"):
        h.download()
    (h.dest / "predictions.jsonl").write_bytes(b"altered")
    with pytest.raises(ValueError, match="incomplete fit"):
        h.download()
    assert not h.calls


@pytest.mark.parametrize("name", ["complete.json", "final/adapter_model.safetensors"])
def test_cloud_reject_transfer_mismatch(remote, name):
    h = remote
    (h.folder / name).write_bytes(b"replaced after the job")
    with pytest.raises(ValueError, match="transfer check"):
        h.download()
    assert not h.dest.exists()
    assert not list(h.dest.parent.iterdir())


def test_cloud_reject_invalid_attempt(remote):
    remote.record["folder"] = "attempts/../other"
    with pytest.raises(ValueError, match="remote path"):
        remote.download()
    assert not remote.calls and not remote.dest.exists()


@pytest.mark.parametrize("field", ["plan", "job", "files"])
def test_cloud_reject_invalid_receipt(remote, field):
    h = remote
    path = h.folder / h.io.RECEIPT
    receipt = h.io.read(path)
    receipt[field] = {"../unexpected": "0" * 64} if field == "files" else "wrong"
    path.write_text(json.dumps(receipt))
    h.record["digest"] = h.io.sha(path)
    with pytest.raises(
        ValueError, match="file name" if field == "files" else "Wrong job"
    ):
        h.download()
    assert h.calls == [h.io.RECEIPT] and not h.dest.exists()


def test_crossover_order(study):
    order = study().cli.fit_order()
    assert len(order) == 6
    cells = {"wish-balanced", "wish-skewed", "mention-balanced", "mention-skewed"}
    for row in order:
        assert len(row) == 4 and set(row) == cells
    for first in cells:
        for pos in range(4):
            assert sum(row[pos] == first for row in order) in (1, 2)
        for other in cells - {first}:
            assert sum(row.index(first) < row.index(other) for row in order) == 3


def test_cloud_volume_index(remote):
    import cloud

    h = remote

    def read(path):
        assert path == f"/{h.pin}/pilot/published.json"
        yield json.dumps(h.record).encode()

    volume = SimpleNamespace(read_file=read)
    assert cloud.published(volume, h.plan, h.pin) == {
        "plan": h.pin,
        "records": {"pilot": h.record},
    }
    h.record["folder"] = "../../unknown"
    with pytest.raises(ValueError, match="publication"):
        cloud.published(volume, h.plan, h.pin)


def test_parallel_budget_sealed_in_plan(study):
    import cloud

    pilot = study()
    main = study(False)
    main.plan["pilot_check"] = {"passed": True, "rough_gpu_hours": 1}
    assert cloud.dispatch_limits(pilot.plan) == (1, 3600)
    assert cloud.dispatch_limits(main.plan) == (1, 28800)
    for width in (1, 2, 3, 4, 5, 6):
        main.plan["parallel_blocks"] = width
        assert cloud.dispatch_limits(main.plan) == (width, 28800 // width)
    main.plan["pilot_check"]["rough_gpu_hours"] = 6.8
    with pytest.raises(ValueError, match="budget"):
        cloud.inputs(main.root, main.plan)
    for width in (True, 0, 7, -1, 3.5):
        main.plan["parallel_blocks"] = width
        with pytest.raises(ValueError, match="parallel"):
            cloud.inputs(main.root, main.plan)
    pilot.plan["parallel_blocks"] = 2
    with pytest.raises(ValueError, match="parallel"):
        cloud.inputs(pilot.root, pilot.plan)


def test_compact_export_checks_returned_hashes(study, monkeypatch):
    import report_crossover as report

    h = study(False)
    monkeypatch.setattr(report, "PIN", h.pin)
    records = {}
    for job in h.io.jobs(h.plan):
        out = h.root / "cuda" / job[0]
        s = h.io.fit(h.root, h.root / "inputs", out, h.plan, h.pin, job, "cuda")
        s["initial_sha256"] = f"{job[2]:064x}"
        s["elapsed_s"] = 20
        for name, width in [("training", 112), ("predictions", 102)]:
            stats = s["performance"][name]
            stats.update(
                examples=800,
                prompt_tokens=800 * width,
                examples_per_second=800 / stats["seconds"],
                peak_cuda_tensor_bytes=10,
                peak_cuda_reserved_bytes=11,
            )
        (out / "summary.json").write_text(json.dumps(s))
        receipt = out / h.io.RECEIPT
        r = h.io.read(receipt)
        r["files"]["summary.json"] = h.io.sha(out / "summary.json")
        receipt.write_text(json.dumps(r))
        records[job[0]] = {"digest": h.io.sha(receipt)}
    path = h.root / "dispatch-test/returned.json"
    path.parent.mkdir()
    h.io.write(path, {"plan": h.pin, "records": records})
    rows = report.verify(h.root)
    assert len(rows) == 24 and rows[-1]["block"] == 5
    assert rows[0]["training_seconds"] == 12
    s["performance"]["training"]["examples"] = 1
    with pytest.raises(ValueError, match="performance"):
        report.performance(h.job, s)
    records[h.job[0]]["digest"] = "f" * 64
    path.write_text(json.dumps({"plan": h.pin, "records": records}))
    with pytest.raises(ValueError, match="coordinator"):
        report.verify(h.root)


def test_resume_files_after_network_drop(remote):
    import cloud

    h = remote
    attempts = []

    def flaky(path):
        name = path.split("/")[-1]
        attempts.append(name)
        if name == h.io.RECEIPT:
            yield (h.folder / name).read_bytes()
        else:
            yield b"interrupted"
            raise ConnectionError("offline")

    with pytest.raises(ConnectionError):
        cloud.download(
            SimpleNamespace(read_file=flaky), h.local, h.plan, h.pin, h.job, h.record
        )
    assert attempts[0] == h.io.RECEIPT and len(attempts) == 2
    assert not h.dest.exists()
    h.download()
    assert h.io.RECEIPT not in h.calls
    assert h.io.inventory(h.dest) == h.io.inventory(h.folder)
