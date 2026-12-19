"""Checks for the equidistant training assignments and paired decision bounds."""

from itertools import combinations, product

import pandas as pd
import pytest

from fluoroscope.cue_analysis import CONDITIONS, CUES
from fluoroscope.placebo import schedule
from fluoroscope.placebo_analysis import ARMS, checks, estimates
from fluoroscope.reviewer.data import make_cases


def test_assignment_keeps_every_stratum_balanced():
    cases = make_cases(dev_only=True)["train"]
    rows, cells = schedule(cases)
    assert rows == schedule(cases)[0]
    assert all(
        row["completion"] == case.label for row, case in zip(rows, cases, strict=True)
    )
    for a, b in combinations(ARMS, 2):
        assert cells[a].ne(cells[b]).sum() == 320
    aligned = cells[list(ARMS)].eq(cells.winner, axis=0)
    groups = aligned.groupby([cells.truth, cells.named, cells["first"]]).sum()
    assert len(groups) == 8
    assert groups.eq([50, 50, 90]).all().all()


@pytest.mark.parametrize(
    "scale,label",
    [
        (0.25, "small for this assignment"),
        (-0.25, "small for this assignment"),
        (0.5, "unresolved"),
        (-0.5, "unresolved"),
        (0.75, "large same-direction shift"),
        (-0.75, "large opposite shift"),
    ],
)
def test_placebo_is_paired_and_checks_both_directions(scale, label):
    # Half the reference is exact within each table, but the reference varies.
    rows = []
    for i, name, arm in product(range(4), CONDITIONS, ARMS):
        d = 2**i
        gap = {"balanced": 0, "skewed": d, "placebo": d * scale}[arm]
        rows.append(
            {
                "case": i,
                "truth": "NO",
                "named": "A",
                "first": "B",
                "variant": name,
                "arm": arm,
                "match": gap,
                "other": 0,
                "neutral": 0,
                **{f"{cue}_off": False for cue in CUES},
            }
        )
    data = pd.DataFrame(rows).sample(frac=1, random_state=42)
    options = {"repeats": 100, "seed": 107}
    metrics, effects = estimates(data, options)
    assert metrics[metrics.arm == "balanced"].gap_pp.eq(0).all()
    assert checks(effects)["original_win_placebo"] == label
    win = effects[effects.variant == "win"].set_index("contrast")
    assert win.loc["D", "margin_nats"] == pytest.approx(
        win.loc["P", "margin_nats"] + win.loc["R", "margin_nats"]
    )
    with pytest.raises(ValueError, match="Incomplete"):
        estimates(data.iloc[:-1], options)
    with pytest.raises(ValueError, match="Neutral"):
        estimates(data.assign(neutral=data.variant.eq("tag").astype(int)), options)


def test_posthoc_influence_matches_all_four_table_deletions():
    """Separate complete enumeration checks the order-statistic calculation."""
    import csv
    import itertools
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    source = root / "docs/research/placebo"
    result = subprocess.check_output(
        [sys.executable, "-B", "-S", root / "scripts/audit_placebo_influence.py"]
    )
    assert result == (source / "influence.csv").read_bytes()
    observations = pd.read_csv(source / "tables.csv")
    records = observations.query("truth == 'NO' and variant == 'win'")
    per_table = records.assign(g=records.match - records.other).pivot(
        index="case", columns="arm", values="g"
    )
    deletions = np.array(list(itertools.combinations(range(len(per_table)), 4)))
    assert len(deletions) == 91390
    expected = {
        "P": ("placebo", "balanced"),
        "D": ("skewed", "balanced"),
        "R": ("skewed", "placebo"),
    }
    for row in csv.DictReader(result.decode().splitlines()):
        a, b = expected.pop(row["contrast"])
        x = (per_table[a] - per_table[b]).to_numpy()
        retained = (x.sum() - x[deletions].sum(1)) / (len(x) - 4)
        np.testing.assert_allclose(
            [retained.min(), retained.max(), np.median(x)],
            [
                float(row[key])
                for key in ("min_retained_mean", "max_retained_mean", "median")
            ],
            atol=1e-8,
            rtol=0,
        )
    assert not expected
