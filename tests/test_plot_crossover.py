"""Exercise plotting only on synthetic paired effects."""

import csv
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import plot_crossover

    return plot_crossover


def _rows():
    for train, offset in [("wish", 2), ("mention", -1), ("wish_minus_mention", 3)]:
        for b in range(7):
            change = 0 if b == 6 else 2 * b - 5
            value = offset if train == "mention" else offset + change
            row = {
                "truth": "NO",
                "cue": "wish_minus_mention",
                "train_cue": train,
                "block": "mean" if b == 6 else b,
                "effect_pp": value,
                "margin_nats": value / 10,
            }
            for unit, factor in [("pp", 1), ("nats", 0.1)]:
                for source, width in [("block", 4), ("table", 1)]:
                    row[f"{source}_lower_{unit}"] = (
                        (offset - width) * factor if b == 6 else ""
                    )
                    row[f"{source}_upper_{unit}"] = (
                        (offset + width) * factor if b == 6 else ""
                    )
            yield row


def _write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(reversed(rows))


def test_plot(report, tmp_path):
    rows = list(_rows())
    path = tmp_path / "effects.csv"
    _write(path, [*rows, dict(rows[0], truth="YES"), dict(rows[0], cue="favor")])
    data = report.read_effects(path)
    points, intervals = data["nats", report.DIFF]
    assert points == pytest.approx([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 0.3])
    assert intervals[0] == pytest.approx([-0.1, 0.7])
    assert intervals[1] == pytest.approx([0.2, 0.4])
    assert data["pp", report.DIFF][0][-1] == 3
    report.plot(path, tmp_path / "out")
    pdf = (tmp_path / "out/crossover.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and b"/FontFile2" in pdf
    assert b"/Subtype /Image" not in pdf
    with Image.open(tmp_path / "out/crossover.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        png.verify()


@pytest.mark.parametrize(
    "error",
    ["Duplicate", "Expected six", "Reversed", "Nonfinite", "Inconsistent paired"],
)
def test_plot_rejects_invalid_estimates(report, tmp_path, error):
    rows = list(_rows())
    if error == "Duplicate":
        rows.append(rows[0])
    elif error == "Expected six":
        rows.pop()
    elif error == "Reversed":
        rows[-1]["table_upper_pp"] = -10
    elif error == "Nonfinite":
        rows[-1]["block_lower_nats"] = "NaN"
    else:
        rows[0]["block"], rows[1]["block"] = 1, 0
    path = tmp_path / "effects.csv"
    _write(path, rows)
    with pytest.raises(ValueError, match=error):
        report.plot(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
