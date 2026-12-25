"""Exercise the centered figure with synthetic counts and control rates."""

import csv
from itertools import combinations
from pathlib import Path

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image


@pytest.fixture
def figure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import centered_plot

    return centered_plot


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "primary.csv"
    path.write_text(
        "model,n,early_yes,late_yes,early_only,late_only,invalid_pairs,delta,lo,hi,"
        "agreement,decisive,copy_early,copy_decisive,copy_coverage,extra,zero_upper\n"
        "llama,40,13,21,3,11,0,-0.2,-0.4,-0.025,0.7,0.425,0.05,0.85,0.9,x,\n"
        "qwen,40,14,8,7,1,0,0.15,0.025,0.275,1,0.75,0.15,0.8,1,x,\n"
        "gemma,40,21,21,6,6,0,0,-0.175,0.175,0.825,0.65,0.025,0.65,0.95,x,\n"
        "hosted,40,0,0,0,0,0,0,,,1,1,0,1,1,x,0.0721575\n"
    )
    return path


def test_centered_export(figure, source, tmp_path):
    out = tmp_path / "plots"
    figure.plot(source, out)
    pdf = (out / "centered.pdf").read_bytes()
    assert b"/FontFile2" in pdf and b"/Subtype /Image" not in pdf
    with Image.open(out / "centered.png") as png:
        assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        png.verify()


@pytest.mark.parametrize("bounds", [",", "0,0"])
def test_switches_and_floor(figure, source, bounds):
    source.write_text(source.read_text().replace("0,,,1,1", f"0,{bounds},1,1"))
    data = figure.read_primary(source)
    assert list(data.index) == ["qwen", "gemma", "llama", "hosted"]
    fig = figure.make_figure(data)
    texts = [t.get_text() for t in fig.texts]
    assert "+15.0" in texts and "−20.0" in texts
    assert any("uninformative" in s for s in texts)
    assert "U 7.2%" in texts
    assert any("one-sided 95% upper bound on disagreement" in s for s in texts)
    assert [t.get_text() for t in fig.texts if t.get_color() == figure.RUST] == [
        "75.0",
        "65.0",
        "65.0",
        "70.0",
        "42.5",
        "90.0",
    ]
    points = [line for line in fig.axes[0].lines if line.get_marker() == "o"]
    assert [p.get_xdata()[0] for p in points] == pytest.approx([15, 0, -20, 0])
    assert points[1].get_markerfacecolor() == figure.BLUE
    assert points[3].get_markerfacecolor() == "white"
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    boxes = [
        t.get_window_extent(canvas.get_renderer())
        for t in [*fig.texts, *fig.axes[0].get_xticklabels()]
    ]
    assert all(fig.bbox.fully_contains(*p) for box in boxes for p in box.get_points())
    assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))


def test_invalid_reply_can_change_yes_total(figure, source):
    source.write_text(source.read_text().replace("14,8,7,1,0", "14,8,6,1,1"))
    data = figure.read_primary(source)
    assert data.loc["qwen", "delta"] == 0.15


def test_all_at_floor(figure, source):
    rows = source.read_text().splitlines()
    header = rows[0].removesuffix(",zero_upper")
    floor = rows[-1].rsplit(",", 1)[0]
    source.write_text(
        "\n".join([header, *(floor.replace("hosted", m) for m in figure.MODELS)])
    )
    fig = figure.make_figure(figure.read_primary(source))
    left, right = fig.axes[0].get_xlim()
    assert left < 0 < right and left == -right
    assert not any("U gives" in t.get_text() for t in fig.texts)


def test_rejects_bad_summary(figure, source):
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for change in (
        {"model": "gemma"},
        {"n": 0},
        {"early_only": 3.5},
        {"early_only": 4},
        {"delta": 0.2},
        {"hi": -0.5},
        {"lo": ""},
        {"copy_coverage": 95},
        {"zero_upper": 0.2},
        {"agreement": "nan"},
    ):
        with source.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows([dict(rows[0], **change), *rows[1:]])
        with pytest.raises(ValueError):
            figure.read_primary(source)
