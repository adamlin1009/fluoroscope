import csv
from pathlib import Path

import pytest
from test_evidence_analysis import synthetic_rows


def test_report_repeated_display_and_replay(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evidence_report as report
    import wording

    sources = {str(p): wording.io.sha(p) for p in Path("scripts").glob("*.py")}
    monkeypatch.setattr(
        wording, "checked", lambda *_: (None, {"sources": sources}, None, None)
    )

    rows = synthetic_rows()
    info = {
        "plan": "synthetic",
        "fits": {
            fit: {
                "elapsed_s": 2,
                "stats": {
                    "evidence": {
                        "examples": 1050,
                        "seconds": 1.5,
                        "peak_cuda_tensor_bytes": 1,
                        "peak_cuda_reserved_bytes": 2,
                    }
                },
            }
            for fit in report.FITS
        },
    }
    out = tmp_path / "report"
    src = "scripts/audit_evidence.py"
    sources[src] = ""
    with pytest.raises(ValueError, match="Analysis source changed"):
        report.report(rows, [], info, None, out)
    sources[src] = wording.io.sha(Path(src))
    stats = info["fits"]["base"]["stats"]
    stats["other"] = stats["evidence"]
    with pytest.raises(ValueError, match="only the evidence panel"):
        report.report(rows, [], info, None, out)
    del stats["other"]
    with pytest.raises(ValueError, match="Repeated display"):
        report.report(rows, [], info, None, out)
    assert not out.exists()
    for r in rows:
        if r["case"] in report.REPEAT:
            lines = r["prompt"].splitlines()
            high = r["named"] if r["truth"] == "YES" else "B"
            assert r["named"] == "A"
            for i in [3, 4]:
                lines[i] = lines[i][:4] + (
                    "99 | 99 | 99" if lines[i][0] == high else "93 | 93 | 93"
                )
            r["prompt"] = "\n".join(lines)
    report.report(rows, [], info, None, out)
    with pytest.raises(ValueError):
        report.report(rows, [], info, None, out)
    report.replay(out)
    with (out / "counts.csv").open() as f:
        base = next(csv.DictReader(f))
        assert base == {
            "fit": "base",
            "pairs": "525",
            "rank_ties": "525",
            "verdict_ties": "1050",
            "other_tokens": "1050",
        }
    with (out / "sensitivity.csv").open() as f:
        first, *rest = list(csv.DictReader(f))
        assert len(rest) == 6 and rest[-1]["block"] == "mean"
        assert first["block"] == "0"
        assert float(first["by_dataset_pp"]) == pytest.approx(
            (-18.75 * 35 - 25 * 25) / 105
        )
        assert float(first["by_display_pp"]) == pytest.approx(
            (-18.75 * 35 - 25 * (24 + 1 / 3)) / 103
        )
    (out / "counts.csv").write_text("")
    with pytest.raises(ValueError, match="counts.csv"):
        report.replay(out)
