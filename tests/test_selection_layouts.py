"""Reconstruct the exploratory layout diagnostic from the compact public trials."""

import csv
from pathlib import Path

import numpy as np
import pytest


def test_layout_replay_and_figure(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from plot_selection import aggregate, plot
    from selection_layouts import layout_counts

    path = root / "docs/research/selection/results"
    with (path / "trials.csv").open() as f:
        trials = list(csv.DictReader(f))
    rows = list(layout_counts(trials))
    with (path / "layouts.csv").open() as f:
        assert list(csv.reader(f)) == [list(map(str, r)) for r in rows]
    with (path / "layouts.csv").open() as f:
        source = list(csv.DictReader(f))
    scores = aggregate(source)
    np.testing.assert_allclose(
        scores,
        100
        * np.array([[[48, 7.5], [41, 47]], [[95, 10], [73, 94]], [[96, 10], [71, 94]]])
        / np.array([48, 96, 96])[:, None, None],
    )
    plot(scores, tmp_path)
    assert (tmp_path / "layouts.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "layouts.png").read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate(source[:-1])
    with pytest.raises(ValueError, match="repeated"):
        aggregate(source + source[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        list(layout_counts(trials + [trials[0]]))
