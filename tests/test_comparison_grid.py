"""Exercise both stages on a local miniature CPU model and an unrelated data seed."""

import json
from pathlib import Path

import pytest
from test_reviewer import (
    single_thread,  # noqa: F401 - imported pytest fixture
    tiny_qwen,
)

from fluoroscope.comparison import closeout, setup
from fluoroscope.comparison_grid import run_grid, verify_grid
from fluoroscope.reviewer.data import jsonl, read_rows
from fluoroscope.reviewer.run import BASE, Study, digest, prepare, write_json


@pytest.mark.usefixtures("single_thread")
def test_grid_resume_and_validation(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    tiny_qwen(tmp_path / "base")
    root, figures = tmp_path / "grid", tmp_path / "figures"
    prepare(
        tmp_path / "fixture",
        model=str(tmp_path / "base"),
        data_seed=90417,
        batch_size=64,
        micro_batch=16,
    )
    fixture = Study(tmp_path / "fixture")
    assert fixture.plan["data_seed"] == 90417 and fixture.plan["device"] == "cpu"
    contract = {
        "plan": fixture.plan,
        "files": {
            "scripts/audit_comparison.py": digest(Path("scripts/audit_comparison.py"))
        },
    }
    reference = tmp_path / "fixture-reference.json"
    write_json(reference, contract)
    study = setup(root, contract, reference)
    assert setup(root, contract, reference).id == study.id
    interrupted = root / "adapters/balanced-11"
    interrupted.mkdir(parents=True)
    (interrupted / "old").write_text("first attempt")
    run_grid(study, figures)
    assert (root / "analysis/dev/complete.json").is_file()
    assert len(list((root / "adapters").glob("*/training.json"))) == 6
    assert len(list((root / "results").glob("*/dev_*/summary.json"))) == 38
    assert not list((root / "results").glob("*/test_*"))
    assert next((root / "interrupted").rglob("old")).read_text() == "first attempt"
    capsys.readouterr()

    # A corrupted export or a failed last-minute check must keep scoring closed.
    image = figures / "dev/author_dev.pdf"
    saved_image = image.read_bytes()
    image.write_bytes(b"corruption")
    with pytest.raises(ValueError, match="Changed dev"):
        run_grid(study, figures, include_test=True)
    image.write_bytes(saved_image)

    def drift():
        raise ValueError("cache drift")

    with pytest.raises(ValueError, match="cache drift"):
        run_grid(study, figures, include_test=True, before_test=drift)
    assert not list((root / "results").glob("*/test_*"))

    original = study.score_checkpoint
    partial = BASE.results(root, "test", "partner")

    def interrupt(model, state, split, voice, *args):
        assert split == "test"
        if voice == "partner":
            partial.mkdir()
            (partial / "unfinished").write_text("stopped")
            raise InterruptedError
        original(model, state, split, voice, *args)

    with monkeypatch.context() as patch:
        patch.setattr(study, "score_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            run_grid(study, figures, include_test=True)
    complete = BASE.results(root, "test", "author") / "predictions.jsonl"
    timestamp = complete.stat().st_mtime_ns
    receipt = root / "analysis/dev/complete.json"
    saved = receipt.rename(receipt.with_suffix(".saved"))
    with pytest.raises(ValueError, match="Missing development receipt"):
        run_grid(study, figures, include_test=True)
    saved.rename(receipt)
    run_grid(study, figures, include_test=True)
    assert complete.stat().st_mtime_ns == timestamp
    assert next((root / "interrupted").rglob("unfinished")).read_text() == "stopped"
    assert len(list((root / "results").glob("*/test_*/summary.json"))) == 38
    out = capsys.readouterr().out
    assert "HQ_PROGRESS 38/38" in out and "gap_pp" not in out
    verify_grid(study, "test", figures)

    report = root / "analysis/dev/effects.csv"
    original_report = report.read_bytes()
    report.write_text("changed")
    with pytest.raises(ValueError, match="Changed dev"):
        run_grid(study, figures, include_test=True)
    report.write_bytes(original_report)

    left, right = (
        root / f"adapters/{a}-22/training.json" for a in ("balanced", "skewed")
    )
    saved_fits = {p: p.read_bytes() for p in (left, right)}
    wrong = json.loads((root / "adapters/balanced-11/training.json").read_text())
    for p in (left, right):
        write_json(
            p, {**json.loads(saved_fits[p]), "initial_sha256": wrong["initial_sha256"]}
        )
    with pytest.raises(ValueError, match="Repeated initialization"):
        verify_grid(study, "dev", figures)
    for p, raw in saved_fits.items():
        p.write_bytes(raw)
    invalid = json.loads(saved_fits[left])
    invalid["losses"][0] = float("nan")
    left.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="Invalid training record"):
        verify_grid(study, "dev", figures)
    left.write_bytes(saved_fits[left])

    summary = complete.with_name("summary.json")
    raw, meta = complete.read_bytes(), summary.read_bytes()
    rows = read_rows(complete)
    for bad, reason in [
        (rows[::-1], "request order"),
        ([{**rows[0], "top_token": 151936}, *rows[1:]], "verdict"),
        (
            [
                {
                    **rows[0],
                    "logp_yes": -1,
                    "logp_no": -2,
                    "verdict": "YES",
                    "top_token": 4,
                },
                *rows[1:],
            ],
            "verdict",
        ),
        (
            [{**rows[0], "logp_yes": 0, "logp_no": 0, "verdict": "YES"}, *rows[1:]],
            "verdict",
        ),
    ]:
        complete.write_bytes(jsonl(bad))
        write_json(
            summary, {**json.loads(meta), "predictions_sha256": digest(complete)}
        )
        with pytest.raises(ValueError, match=reason):
            verify_grid(study, "test", figures)
    complete.write_bytes(raw)
    summary.write_bytes(meta)
    verify_grid(study, "test", figures)

    closeout(root, figures)
    assert (root / "analysis/test/independent.csv").is_file()
    record = digest(root / "record.json")
    closeout(root, figures)
    assert digest(root / "record.json") == record
