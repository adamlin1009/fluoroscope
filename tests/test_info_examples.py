"""Check the constructed examples independently of archived preference data."""

from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lib():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        import info_examples

        yield info_examples


@pytest.fixture(scope="module")
def tables(lib):
    return {mode: lib.curves(mode) for mode in ("one", "three")}


def test_bound_matches_full_sweep_at_25(tables):
    from info_theory import verify

    checked = verify()
    for mode, table in tables.items():
        assert table[25] == (142506, *checked[mode])
        assert len(table) == 31
        for b, (count, vote, local, selected) in enumerate(table):
            assert count == comb(30, b)
            assert all(0 <= x <= 1 for x in (vote, local, selected))
            if mode == "one":
                assert (vote > local) == (1 <= b <= 28)
                assert (vote < selected) == (2 <= b <= 28)
                assert (vote > selected) == (b <= 1)
                assert (selected == 1) == (b >= 15)
            else:
                assert vote == local > selected
        assert table[30][1] == table[30][2] == 1
        assert table[0][1] == table[0][2]


@pytest.mark.parametrize("mode", ["one", "three"])
def test_tie_averaging_by_direct_count(tables, mode):
    # Use unordered ballots, deliberately changing pattern order from the generator.
    x = np.array([row for row in product((0, 1), repeat=5) if 1 <= sum(row) <= 2])
    y = x[:, 0] if mode == "one" else x[:, :3].sum(axis=1) >= 2
    errors = (x != y[:, None]).astype(np.int64)
    correct = 15 - errors.sum(axis=0)
    for k in range(6):
        positions = np.array(list(combinations(range(30), k)), dtype=np.int64)
        sub = errors[positions % 15].sum(axis=1)
        for b, losses in ((k, sub), (30 - k, 2 * errors.sum(axis=0) - sub)):
            top = losses == losses.min(axis=1, keepdims=True)
            # A uniform tie of one to five leaders has a common denominator of 60.
            total = ((top @ correct) * (60 // top.sum(axis=1))).sum()
            assert tables[mode][b][3] == Fraction(int(total), 15 * 60 * len(top))


def test_static_file_is_reproducible(lib, tmp_path):
    out = tmp_path / "new" / "examples.html"
    lib.render(out)
    assert (
        out.read_bytes()
        == (ROOT / "docs/research/local-information/figures/examples.html").read_bytes()
    )
    html = out.read_text()
    assert "__CURVES__" not in html
    assert "https:" not in html and "http:" not in html
    with pytest.raises(FileExistsError):
        lib.render(out)
    with pytest.raises(ValueError):
        lib.curves("archive")


def test_reference_judge_closed_form(tables):
    """Use inclusion and exclusion, with no error states or ballot enumeration."""
    for b, (n, _, _, selected) in enumerate(tables["one"]):
        # A given set of k other judges matches the correct judge on every
        # draw iff the opposite side is a nonempty subset of the other 4-k.
        chance = sum(
            Fraction(
                (-1) ** k * comb(4, k) * comb(2 * (2 ** (4 - k) - 1), b), (k + 1) * n
            )
            for k in range(5)
        )
        assert selected == (7 + 8 * chance) / 15
