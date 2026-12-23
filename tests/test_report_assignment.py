"""Exercise the aggregate-only path on synthetic summary rows."""

import csv
import json
from itertools import product
from pathlib import Path

import pytest
from PIL import Image


def test_assignment_reporting(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_assignment as report

    root = tmp_path / "fixture"
    out = tmp_path / "out"
    (root / "analysis").mkdir(parents=True)
    (root / "plan.json").write_text("{}")
    monkeypatch.setattr(report, "PLAN", report.digest(root / "plan.json"))
    for name in report.TABLES:
        (root / "analysis" / f"{name}.csv").write_text("fixture\n")
    with (root / "analysis/independent.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "truth",
                "cue",
                "pair",
                "seed",
                "format",
                "effect_pp",
                "lower_pp",
                "upper_pp",
            ]
        )
        for truth, cue, pair in product(("NO", "YES"), report.CUES, report.DISPLAY):
            w.writerow([truth, cue, pair, "mean", "hidden", 0, -5, 1.25])
    for pair, arm, seed, fmt in product(
        report.PAIRS, ("balanced", "skewed"), (22, 33), ("printed", "hidden")
    ):
        name = f"{pair}-{arm}-{seed}"
        d = root / "results" / name / fmt
        d.mkdir(parents=True)
        (d / "summary.json").write_text(
            json.dumps(
                {
                    "identity": {"plan": report.PLAN, "format": fmt, "adapter": name},
                    "performance": {"examples": 1200},
                }
            )
        )
    hashes = {
        str(p.relative_to(root)): report.digest(p)
        for p in root.rglob("*")
        if p.is_file()
    }
    record = root / "record.json"
    record.write_text(json.dumps({"sha256": hashes}))
    pin = report.digest(record)
    with pytest.raises(ValueError, match="inventory"):
        report.export(root, out, "wrong")
    report.export(root, out, pin)
    panel = report.load(out)
    assert panel["NO", "favor", "contrast"] == (0, -5, 1.25)
    report.draw(panel, out)
    assert (out / "assignment.pdf").read_bytes().startswith(b"%PDF")
    with Image.open(out / "assignment.png") as image:
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
    (out / "effects.csv").write_text("unexpected")
    with pytest.raises(ValueError, match="Changed report"):
        report.load(out)
