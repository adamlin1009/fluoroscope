"""Check public replay, source binding and the archived wish comparison."""

import json
from itertools import product
from pathlib import Path

import pytest
import test_replay_mention as fixture
from PIL import Image
from test_replay_neutral import _write


def test_reproduce_mention(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_mention as report

    root, out = tmp_path / "trial", tmp_path / "public"
    src = root / "analysis"
    src.mkdir(parents=True)
    (root / "plan.json").write_text("{}")
    monkeypatch.setattr(report, "PLAN", report.digest(root / "plan.json"))
    old = tmp_path / "previous.csv"
    _write(
        old,
        [
            {
                "pair": pair,
                "seed": "mean",
                "truth": "NO",
                "format": "hidden",
                "cue": "gap",
                "effect_pp": i,
                "margin_nats": 2 * i,
            }
            for i, pair in enumerate(("original", "5101", "5102"))
        ],
    )
    monkeypatch.setattr(report, "OLD", old)
    monkeypatch.setattr(report, "OLD_HASH", report.digest(old))
    for stem in ("repeat", "counts"):
        (src / f"{stem}.csv").write_text("synthetic\n")
    _write(src / "tables.csv", fixture._tables())
    data = [
        dict(row, pair=pair) for pair in report.GROUPS for row in fixture._effects()
    ]
    for stem in ("independent", "effects"):
        _write(src / f"{stem}.csv", data)
    for pair, arm, seed in product(
        ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33)
    ):
        key = f"{pair}-{arm}-{seed}"
        target = root / "results" / key / "hidden"
        target.mkdir(parents=True)
        (target / "summary.json").write_text(
            json.dumps(
                {
                    "identity": {
                        "adapter": key,
                        "plan": report.PLAN,
                        "format": "hidden",
                    },
                    "performance": {"examples": 800},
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
    with pytest.raises(ValueError, match="inventory"):
        report.export(root, out, "bad")
    report.export(root, out, report.digest(record))
    result = json.loads((out / "summary.json").read_text())["batch_check"][
        "margin_nats"
    ]
    assert result["archived_wish_minus_mention"] == pytest.approx(2 - 91 / 200)
    assert result["matched_wish_minus_mention"] == pytest.approx(-182 / 200)
    report.draw(report.load(out), out)
    assert (out / "mention.pdf").read_bytes().startswith(b"%PDF")
    with Image.open(out / "mention.png") as image:
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
    (out / "repeat.csv").write_text("altered")
    with pytest.raises(ValueError, match="Changed"):
        report.load(out)


def test_historical_gap_digest(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_mention as report

    saved = json.loads(report.OLD.with_name("summary.json").read_text())
    assert report.OLD_HASH == saved["files"]["effects.csv"] == report.digest(report.OLD)
