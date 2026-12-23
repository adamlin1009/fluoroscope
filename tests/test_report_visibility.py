"""Compact reporting from a synthetic, zero-error panel."""

import csv
import json
from itertools import product
from pathlib import Path

import pytest
from PIL import Image


def test_aggregate_and_draw(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_visibility as report

    run, output = tmp_path / "run", tmp_path / "compact"
    analysis = run / "analysis"
    analysis.mkdir(parents=True)
    (run / "plan.json").write_text("{}")
    monkeypatch.setattr(report, "PLAN", report.digest(run / "plan.json"))
    for name in report.TABLES:
        (analysis / f"{name}.csv").write_text("synthetic\n")
    with (analysis / "independent.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "seed",
                "stratum",
                "tables",
                "cue",
                "format",
                "effect_pp",
                "lower_pp",
                "upper_pp",
                "margin_nats",
                "lower_nats",
                "upper_nats",
            ]
        )
        for cue, fmt in product(
            ("wish", "mention", "wish_minus_mention"),
            ("printed", "hidden", report.DIFF),
        ):
            writer.writerow(["mean", "all", 200, cue, fmt, 0, 0, 0, -0.2, -0.45, 0.33])
    for s, a, fmt in product(
        (11, 22, 33), ("balanced", "skewed"), ("printed", "hidden")
    ):
        folder = run / "results" / f"{a}-{s}" / fmt
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(
            json.dumps(
                {"performance": {"examples": 1200}, "identity": {"plan": report.PLAN}}
            )
        )
    manifest = {
        str(f.relative_to(run)): report.digest(f) for f in run.rglob("*") if f.is_file()
    }
    record = run / "record.json"
    record.write_text(json.dumps({"sha256": manifest}))
    pin = report.digest(record)
    with pytest.raises(ValueError, match="inventory"):
        report.export(run, output, "wrong")
    report.export(run, output, pin)
    panel = report.load(output)
    report.draw(panel, output)
    assert (output / "visibility.pdf").read_bytes().startswith(b"%PDF")
    with Image.open(output / "visibility.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
    (output / "counts.csv").write_text("altered")
    with pytest.raises(ValueError, match="aggregate"):
        report.load(output)
    (analysis / "counts.csv").write_text("altered")
    with pytest.raises(ValueError, match="Changed file"):
        report.export(run, output, pin)
