"""Verify the post hoc control against the compact development observations."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/research/replication"


def test_replay_neutral_shift(tmp_path):
    out = tmp_path / "check.csv"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            ROOT / "scripts/check_neutral_shift.py",
            DATA,
            out,
        ],
        check=True,
    )
    assert out.read_bytes() == (DATA / "neutral_shift.csv").read_bytes()
    control = pd.read_csv(out)
    original = pd.read_csv(DATA / "effects.csv")
    scores = pd.read_csv(
        DATA / "tables.csv",
        converters=dict.fromkeys(("match", "other", "neutral"), float),
    )
    for verb in ("win", "lose"):
        rows = (
            scores.query("truth=='NO' and variant==@verb")
            .set_index(["pair", "seed", "case", "arm"])
            .sort_index()
        )
        b = rows.xs("balanced", level="arm")
        s = rows.xs("skewed", level="arm")
        values = control.query("variant==@verb and pair=='mean'").iloc[0]
        effect = original.query(
            "truth=='NO' and scope=='mean' and variant==@verb"
        ).iloc[0]
        assert values.observed_pp == pytest.approx(effect.effect_pp)
        assert values.observed_pp == pytest.approx(
            values.residual_pp + values.offset_only_pp
        )
        assert values.residual_lo_pp <= values.residual_pp <= values.residual_hi_pp
        assert values.residual_min_pp <= values.residual_pp <= values.residual_max_pp
        offset = s.neutral - b.neutral
        imagined = b[["match", "other"]].add(offset, axis=0)
        resid = s[["match", "other"]].gt(0).astype(int) - imagined.gt(0).astype(int)
        assert 100 * (resid.match - resid.other).mean() == pytest.approx(
            values.residual_pp
        )
        before = b.match - b.other
        after = s.match - s.other
        assert ((before < -1e-5) & (after > 1e-5)).sum() == values.toward_match
        assert ((before > 1e-5) & (after < -1e-5)).sum() == values.toward_other
