"""Exercise the isolation figure with synthetic measurements only."""

from itertools import combinations
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image


@pytest.fixture
def figure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import isolation_plot

    return isolation_plot


@pytest.fixture
def source(tmp_path):
    counts = {
        "full": (0, 0),
        "focus": (0, 58),
        "only": (58, 58),
        "implied": (46, 47),
        "named": (36, 34),
    }
    rows = []
    for model in ("llama", "qwen", "gemma"):
        for arm, (main, mirror) in counts.items():
            for mode, count in [("mirror", mirror), ("main", main)]:
                correct = count if model == "qwen" else 12
                invalid = int(arm == "implied")
                rows.append(
                    {
                        "model": model,
                        "mode": mode,
                        "arm": arm,
                        "decisive_correct": correct,
                        "early_false_yes": 0,
                        "late_false_yes": 0,
                        "edit_yes": correct + invalid,
                        "reverse_yes": 58,
                        "invalid": invalid,
                        "extra": "ignored",
                    }
                )
    path = tmp_path / "measurements.csv"
    pd.DataFrame(rows).sample(frac=1, random_state=7).to_csv(path, index=False)
    return path


def test_export(figure, source, tmp_path):
    out = tmp_path / "figures"
    figure.plot(source, out)
    pdf = (out / "isolation.pdf").read_bytes()
    assert b"/FontFile2" in pdf and b"/Subtype /Image" not in pdf
    with Image.open(out / "isolation.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        png.verify()


def test_joint_accuracy_and_ties(figure, source):
    fig = figure.make_figure(figure.read_measurements(source))
    assert len(fig.axes) == 3
    ax = fig.axes[0]
    main = [line for line in ax.lines if line.get_marker() == "o"]
    mirror = [line for line in ax.lines if line.get_marker() == "D"]
    assert [line.get_xdata()[0] for line in main] == pytest.approx(
        [0, 0, 100, 100 * 46 / 58, 100 * 36 / 58]
    )
    assert [line.get_xdata()[0] for line in mirror] == pytest.approx(
        [0, 100, 100, 100 * 47 / 58, 100 * 34 / 58]
    )
    assert any(list(line.get_xdata()) == [80, 80] for line in ax.lines)
    assert {"79.3", "81.0", "100.0", "0.0"} <= {t.get_text() for t in fig.texts}
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    for a, b in zip(main, mirror, strict=True):
        assert not a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer))
    ticks = [tick for panel in fig.axes for tick in panel.get_xticklabels()]
    boxes = [
        item.get_window_extent(renderer) for item in [*fig.texts, *fig.legends, *ticks]
    ]
    assert all(fig.bbox.fully_contains(*p) for box in boxes for p in box.get_points())
    assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))


def test_rejects_bad_measurements(figure, source):
    data = pd.read_csv(source)
    for bad in (
        data.iloc[1:],
        pd.concat([data.iloc[1:], data.iloc[[1]]]),
        data.assign(model="unknown"),
        data.assign(decisive_correct=59),
        data.assign(edit_yes=-1),
        data.assign(early_false_yes=30),
        data.assign(late_false_yes=2.5),
        data.assign(invalid=233),
        data.assign(reverse_yes=""),
    ):
        bad.to_csv(source, index=False)
        with pytest.raises(ValueError):
            figure.read_measurements(source)
