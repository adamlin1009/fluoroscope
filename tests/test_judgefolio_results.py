"""Post-run checks of the released records, with no upstream downloads or fits."""

import json
import re

import numpy as np
import pandas as pd
from PIL import Image

from fluoroscope.judgefolio.audit import verify_tables
from fluoroscope.judgefolio.release import STUDY
from fluoroscope.judgefolio.tables import render

DATA = STUDY / "results"


def test_external_sources_budgets_and_decision(tmp_path):
    assert verify_tables("test", DATA) == 1200
    macro = pd.read_csv(DATA / "macro.csv").set_index("budget")
    np.testing.assert_allclose(
        macro.loc[100, ["v", "s", "h"]],
        [0.85415866, 0.84687986, 0.86409723],
        atol=5e-9,
        rtol=0,
    )
    result = json.loads((DATA / "screen.json").read_text())
    assert not result["continue_study"] and not any(result["checks"].values())
    assert np.all(macro.v_h < 0)
    assert np.all(macro.v_s > 0)
    assert (pd.read_csv(DATA / "omissions.csv").v_s > 0).all()
    render(DATA, tmp_path / "tables.md")
    assert (DATA / "tables.md").read_bytes() == (tmp_path / "tables.md").read_bytes()


def test_unchanged_raw_record_and_stream_inventory():
    doc = json.loads((DATA / "provenance.json").read_text())
    assert len(doc["raw_sha256"]) == 12 * 6
    assert all(re.fullmatch("[a-f0-9]{64}", v) for v in doc["raw_sha256"].values())
    assert {r["commit"] for r in doc["stages"].values()} == {
        "0667f47b71a62ae750db765eb60f949435d24c1c"
    }
    integrity = pd.read_csv(DATA / "integrity.csv").set_index("task")
    inventory = pd.read_csv(DATA / "inventory.csv").set_index("task")
    assert integrity.shared_ids.sum() == 0
    assert integrity.assessment_and_pilot_ids.sum() == 10661
    assert inventory.clusters.sum() == 5957
    assert integrity.refit.sum() == 24000 and integrity.fixed.sum() == 60000
    assert (integrity.refit_redraws == inventory.joint_redraws).all()
    assert (integrity.fixed_redraws == inventory.fixed_redraws).all()
    assert inventory.failures.sum() == 0


def test_alternate_solver_diagnostic_reconciles():
    check = pd.read_csv(DATA / "recount.csv").set_index("task")
    audit = pd.read_csv(DATA / "solver_diagnostic.csv")
    assert check.point_flips.sum() == check.control_flips.sum() == 0
    assert check.joint_fits.sum() == 480000
    assert check.joint_flips.sum() == audit.changed.sum() == 257
    assert audit.query('upstream_status=="fail"').changed.sum() == 192
    assert audit.tiny_to_empty.sum() == 65
    delta = audit.groupby("rep").macro_draw_delta.sum()
    obs = pd.read_csv(DATA / "refit_draws.csv.gz").set_index("rep").v_h
    alt = obs.add(delta, fill_value=0)
    np.testing.assert_allclose(
        (alt - obs).mean(), check.joint_alternate_delta.mean(), atol=1e-13
    )
    np.testing.assert_allclose(
        alt.quantile([0.025, 0.975]), obs.quantile([0.025, 0.975]), atol=1e-13, rtol=0
    )


def test_all_publication_pairs():
    for stem in ("agreement", "calls", "controls", "decomposition", "sources"):
        pdf = (DATA / "figures" / f"{stem}.pdf").read_bytes()
        assert (
            pdf.startswith(b"%PDF")
            and b"/FontFile2" in pdf
            and b"/Subtype /Image" not in pdf
        )
        with Image.open(DATA / "figures" / f"{stem}.png") as im:
            assert im.width >= 2100
            np.testing.assert_allclose(im.info["dpi"], 300, atol=0.01)
            im.verify()
