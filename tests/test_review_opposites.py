"""Replay the decision checks from saved development observations."""

import csv
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_review_tables(tmp_path):
    import review_opposites as review

    review.replay(tmp_path)
    reference = Path("docs/research/reviews/procedure")
    for name in ("opposites.csv", "truth.csv"):
        assert (tmp_path / name).read_bytes() == (reference / name).read_bytes()
    with (tmp_path / "opposites.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    for row in rows:
        same = sum(int(row[f"{v}_winner{r}"]) for v in ("yes", "no") for r in (1, 2))
        assert (
            same + sum(int(row[k]) for k in ("both_correct", "both_wrong", "invalid"))
            == 116
        )
        if row["procedure"] == "named":
            assert same == 0
        if row["procedure"] == "implied":
            assert int(row["exact_to_reverse"]) <= same
            assert int(row["reverse_to_exact"]) == 0


def test_broken_opposites():
    import review_opposites as review

    rows = review.original(review.io.read(review.first.DOC / "cases.json"))
    assert len(review.group(rows)) == 116
    false = next(r for r in rows if r["variant"] == "false")
    with pytest.raises(ValueError, match="Duplicate claim"):
        review.group([*rows, false])


def test_selector_ceiling():
    import review_selection_bound as review

    records = list(review.counts())
    assert len(records) == 12
    assert all(r["target_balanced"] < r["target_skewed"] for r in records)
    assert sum(r["source_pick"] for r in records) == 522
    assert sum(r["oracle"] for r in records) == 516
    assert review.contrast(records)[0] == pytest.approx(100 * 157 / 5040)
    aligned = list(review.counts(misleading=False))
    assert review.contrast(aligned)[0] == pytest.approx(-100 * 85 / 5040)
