"""Check published tie arithmetic directly against the saved arrays and tables."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def jt():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import judge_ties

        yield judge_ties


def test_recover_refit_intervals_and_ceilings(jt):
    from committee_source import read
    from tie_joint import COUNT

    for src in jt.SOURCES:
        folder = jt.ROOT / "sensitivity" / src
        joint = {
            (r["budget"], r["group"], r["metric"]): r
            for r in read(folder / "joint.csv")
        }
        samples = read(folder / "draws.csv")
        gaps = {}
        for b in ["25", "all"]:
            v = [r for r in samples if r["budget"] == b and r["group"] == "all"]
            assert [int(r["rep"]) for r in v] == list(range(COUNT))
            assert min(int(r["min_eligible"]) for r in v) >= 25

            def vec(k, v=v):
                return np.array([float(r[k]) for r in v])

            gaps[b] = vec("cheap") - vec("single")
            rows = [
                ("cheap_vs_single", gaps[b]),
                ("cheap_vs_weighted_calls", vec("cheap_calls") - vec("weighted_calls")),
            ]
            if b == "25":
                rows.extend(
                    [
                        ("single_vs_" + k, vec("single") - vec(k))
                        for k in ("counts_size", "counts_ranks")
                    ]
                )
            for k, values in rows:
                row = joint[b, "all", k]
                np.testing.assert_allclose(
                    np.quantile(values, [0.025, 0.5, 0.975]),
                    [float(row[s]) for s in ("low", "median", "high")],
                    atol=1e-11,
                    rtol=0,
                )
        delta = gaps["all"] - gaps["25"]
        row = joint["all_minus_25", "all", "cheap_vs_single"]
        np.testing.assert_allclose(
            np.quantile(delta, [0.025, 0.5, 0.975]),
            [float(row[s]) for s in ("low", "median", "high")],
            atol=1e-11,
            rtol=0,
        )
        if src == "shp":
            empty = joint["all", "close", "cheap_vs_single"]
            assert empty["valid"] == "0" and not empty["low"] and not empty["point"]


def test_every_pilot_maximizer_has_a_call_floor(jt):
    from committee_source import read
    from tie_bounds import bounds, numeric

    table = read(jt.ROOT / "results/summary.csv")
    limits = read(jt.ROOT / "bounds/constraints.csv")
    for src in jt.SOURCES:
        for budget in map(str, jt.BUDGETS):
            rows = {
                r["group"]: numeric(r)
                for r in table
                if (r["source"], r["budget"]) == (src, budget)
            }
            actual = bounds(rows)
            expected = {
                r["bound"]: float(r["point"])
                for r in limits
                if (r["source"], r["budget"]) == (src, budget)
            }
            assert actual == pytest.approx(expected)
            assert actual["calls_at_least"] == pytest.approx(
                2 - rows["tied"]["fraction"] - rows["single_strict"]["fraction"]
            )
            assert actual["cheap_calls_above_minimum"] >= 0
            assert actual["highest_vs_single"] - actual[
                "lowest_vs_single"
            ] == pytest.approx(rows["all"]["best_erm"] - rows["all"]["worst_erm"])
            rows["all"]["cheap_calls"] = 1
            with pytest.raises(ArithmeticError):
                bounds(rows)


def test_replicate_omissions_report_zero_support(jt):
    from committee_source import read

    leave = read(jt.ROOT / "results/leave_out.csv")
    for src, namespaces in [("rb2", 11), ("shp", 6)]:
        selected = [
            r
            for r in leave
            if r["source"] == src and r["budget"] == "25" and r["group"] == "close"
        ]
        assert len(selected) == namespaces
        assert any(
            float(r["cheap_vs_single"]) < 0 for r in selected if r["support"] != "0"
        )
        for r in selected:
            assert (
                0
                <= float(r["effective"])
                <= float(r["support"]) + 1e-10
                <= float(r["teams"]) + 1e-10
            )
            if not float(r["support"]):
                assert r["cheap_vs_single"] == ""


def test_tie_document_numbers(jt):
    from committee_source import read

    text = (jt.ROOT / "README.md").read_text()

    def f(v):
        return f"{float(v):+.3f}".replace("-", "−")

    def span(x):
        return f"[{f(x['low'])}, {f(x['high'])}]"

    groups = {}
    for src in jt.SOURCES:
        q = {
            (x["budget"], x["group"], x["metric"]): x
            for x in read(jt.ROOT / f"sensitivity/{src}/joint.csv")
        }
        for k in (
            "cheap_vs_weighted",
            "cheap_vs_delegate",
            "cheap_vs_single",
            "cheap_vs_majority",
            "cheap_vs_ridge",
            "cheap_vs_weighted_calls",
            "single_vs_counts_size",
            "single_vs_counts_ranks",
            "weighted_vs_delegate",
        ):
            row = q["25", "all", k]
            formatted = f(row["point"]) + " " + span(row)
            if k == "weighted_vs_delegate":
                formatted = (
                    f(-float(row["point"]))
                    + " ["
                    + f(-float(row["high"]))
                    + ", "
                    + f(-float(row["low"]))
                    + "]"
                )
            assert formatted in text, formatted
        close = q["25", "close", "cheap_vs_single"]
        assert f(close["point"]) + " " + span(close) in text
        row = q["all_minus_25", "all", "cheap_vs_single"]
        assert f(row["point"]) + " " + span(row) in text
        assert span(q["all", "all", "cheap_vs_single"]) in text
        groups[src] = {
            r["budget"]: r
            for r in read(jt.ROOT / "results/summary.csv")
            if r["source"] == src and r["group"] == "all"
        }
    for budget in ("25", "50", "100", "all"):
        ordered = [
            f(groups[src][budget][k])
            for k in ("cheap_vs_single", "cheap_vs_ridge")
            for src in jt.SOURCES
        ]
        assert "| " + budget.capitalize() + " | " + " | ".join(ordered) + " |" in text
    for r in read(jt.ROOT / "results/breakdown.csv"):
        if r["budget"] == "25":
            token = f"{float(r['fraction']) * 100:.2f}% | "
            token += (
                f(r["weighted_vs_single"])
                if float(r["weighted_vs_single"])
                else "0.000"
            )
            assert token in text, token


def test_source_only_extension_never_ships_results(jt, tmp_path):
    import json

    from check_tie_outputs import verify
    from pack_review import extend

    data = {"README.md": b"test"}
    extend(data)
    assert not any(k.endswith((".csv", ".npz", ".npy", ".pdf", ".png")) for k in data)
    assert b"790c98492" not in data["docs/research/judge-ties/plan.md"]
    target = tmp_path / "ties.json"
    target.write_bytes(data["ties.json"])
    verify("results", target)
    raw = json.loads(target.read_text())
    raw["decisions/policies"] = "changed"
    target.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="decisions/policies"):
        verify("pilot", target)


def test_offline_aggregate_viewer(jt, tmp_path):
    import shutil

    import tie_viewer

    built = tie_viewer.html(jt.ROOT)
    assert built == (jt.ROOT / "figures/index.html").read_text()
    assert (
        "__TIE_DATA__" not in built
        and "http://" not in built
        and "https://" not in built
    )
    assert "default-src 'none'" in built
    for src, budgets in tie_viewer.prepare(jt.ROOT).items():
        assert set(budgets) == set(map(str, jt.BUDGETS))
        for b, summary in budgets.items():
            assert summary["teams"] == {"rb2": 462, "shp": 89}[src]
            assert len(summary["intervals"]) == (6 if b in ("25", "all") else 0)
            assert len(summary["parts"]) == 3
    # Reject a group share that no longer agrees with the totals.
    root = tmp_path / "missing"
    (root / "results").mkdir(parents=True)
    for s in jt.SOURCES:
        folder = root / "sensitivity" / s
        folder.mkdir(parents=True)
        shutil.copy(jt.ROOT / "sensitivity" / s / "joint.csv", folder)
    for name in ["summary.csv", "breakdown.csv"]:
        shutil.copy(jt.ROOT / "results" / name, root / "results")
    f = root / "results/breakdown.csv"
    rows = f.read_text().splitlines()
    values = rows[1].split(",")
    column = rows[0].split(",").index("fraction")
    values[column] = str(float(values[column]) + 0.1)
    rows[1] = ",".join(values)
    f.write_text("\n".join(rows) + "\n")
    with pytest.raises(ArithmeticError, match="Components"):
        tie_viewer.prepare(root)
