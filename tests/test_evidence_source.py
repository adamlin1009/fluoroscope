"""Verify the measurement audit with made-up rows. No source download is required."""

import csv
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evidence_source

    return evidence_source


@pytest.mark.parametrize(
    "x,y,expected",
    [
        ("0.505 0.495 0.50", "0.5 0.5 0.5", {"raw_tie", "shown_tie", "both_tie"}),
        ("0.504 0.504 0.504", "0.506 0.5 0.5", {"opposite"}),
        ("0.504 0.504 0.503", "0.5110000000000001 0.5 0.5", {"agree", "fragile"}),
        (
            "0.48 0.49 0.57",
            "0.50 0.50 0.50",
            {"agree", "stable", "stable_majority_against"},
        ),
        (
            "0.49 0.51 0.52",
            "0.5 0.5 0.5",
            {"agree", "stable", "agree_one_against", "stable_one_against"},
        ),
    ],
)
def test_orientation_and_rounding(audit, x, y, expected):
    a, b = (tuple(map(Fraction, s.split())) for s in (x, y))
    flags, display, votes = audit.groups(a, b)
    assert set(flags) == {"all", *expected}
    assert audit.groups(b, a) == (flags, display, votes)


def test_shared_datasets_and_repeated_displays(audit):
    x = (Fraction("0.5"),) * 3
    y = (Fraction("0.5"), Fraction("0.4"), Fraction("0.8"))
    rows = list(audit.summarize([("one", x, y), ("one", y, x), ("two", x, y)]))
    stable = next(r for r in rows if r["group"] == "stable")
    assert (stable["pairs"], stable["datasets"], stable["displays"]) == (3, 2, 1)
    assert stable["run_0_tie"] == stable["majority_tie"] == 3
    assert stable["run_1_wrong"] == stable["run_2_right"] == 3


def test_matrix_guard(audit, tmp_path):
    path = tmp_path / "source.csv"

    def write(n=112):
        with path.open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["Resamples:", *range(30)])
            for i in range(n):
                out.writerow([f"data{i}", *(["0.625"] * 30)])
        return sha256(path.read_bytes()).hexdigest()

    digest = write()
    assert audit.read_matrix(path, digest)["data111"] == (Fraction(5, 8),) * 3
    truncated = write(111)
    with pytest.raises(ValueError, match="digest"):
        audit.read_matrix(path, digest)
    with pytest.raises(ValueError, match="112 UCR"):
        audit.read_matrix(path, truncated)
