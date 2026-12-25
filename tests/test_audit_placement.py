"""Attack the placement preflight using mutations of the rendered prompts."""

from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def panel():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        from audit_placement import audit
        from placement_inputs import rows

        yield audit, rows()


def test_coverage_and_assignment(panel):
    audit, rows = panel
    assert audit(reversed(rows)) == {
        "families": 144,
        "strata": 24,
        "families_per_stratum": 6,
        "tables": 288,
        "requests": 2880,
    }
    with pytest.raises(ValueError, match="Incomplete"):
        audit(rows[1:])
    with pytest.raises(ValueError, match="duplicate"):
        audit([rows[0], *rows])
    for edit in ({"request_id": "wrong"}, {"majority": 1}, {"odd": True}, {"gap": 1.0}):
        with pytest.raises(ValueError, match="Invalid"):
            audit([rows[0] | edit, *rows[1:]])


def test_literal_prompt_and_role_checks(panel):
    audit, rows = panel
    versions = {
        (r["cue"], r["truth"]): r
        for r in rows
        if (r["family"], r["gap"]) == (rows[0]["family"], 1)
    }
    for (cue, truth), row in versions.items():
        opposite = versions[cue, "YES" if truth == "NO" else "NO"]
        with pytest.raises(ValueError, match="Wrong truth"):
            audit([row | {"prompt": opposite["prompt"]}])
        other = {"favor": "oppose", "mention_favor": "mention_oppose"}.get(cue, "favor")
        with pytest.raises(ValueError, match="Invalid cue"):
            audit([row | {"prompt": versions[other, truth]["prompt"]}])
    row = rows[0]
    lines = row["prompt"].splitlines()
    for index, value, message in (
        (3, lines[4], "row order"),
        (3, lines[3][0] + " | 100 | 10 | 10", "percentages"),
        (5, lines[5].replace("higher", "lower"), "claim"),
    ):
        prompt = "\n".join([*lines[:index], value, *lines[index + 1 :]])
        with pytest.raises(ValueError, match=message):
            audit([row | {"prompt": prompt}])


def _exchange(row):
    lines = row["prompt"].splitlines()
    lines[3:5] = lines[4], lines[3]
    return row | {"first": lines[3][0], "prompt": "\n".join(lines)}


def test_unbalanced_layout_and_reused_table(panel):
    audit, rows = panel
    family = rows[0]["family"]
    with pytest.raises(ValueError, match="per stratum"):
        audit([_exchange(r) if r["family"] == family else r for r in rows])
    # Copy an entire family's tables to a different family displayed in reverse.
    source = {
        (r["gap"], r["cue"], r["truth"]): _exchange(r)["prompt"]
        for r in rows
        if r["family"] == family
    }
    target = next(
        r["family"]
        for r in rows
        if r["first"] != rows[0]["first"]
        and all(r[k] == rows[0][k] for k in ("majority", "odd", "named"))
    )
    with pytest.raises(ValueError, match="Duplicate table"):
        audit(
            [
                r | {"prompt": source[r["gap"], r["cue"], r["truth"]]}
                if r["family"] == target
                else r
                for r in rows
            ]
        )


def _numbers(row, high, low):
    lines = row["prompt"].splitlines()
    for i in (3, 4):
        letter = lines[i][0]
        values = high if (row["named"] == letter) == (row["truth"] == "YES") else low
        lines[i] = " | ".join([letter, *map(str, values)])
    return row | {"prompt": "\n".join(lines)}


def test_controlled_gap_intervention(panel):
    audit, rows = panel
    target = next(r["family"] for r in rows if r["majority"] and r["odd"] == 0)
    family = [r for r in rows if r["family"] == target]
    others = [r for r in rows if r["family"] != target]
    small = [_numbers(r, (49, 66, 66), (60, 60, 60)) for r in family if r["gap"] == 1]

    def large(high, low):
        return [_numbers(r, high, low) for r in family if r["gap"] == 9]

    valid = large((53, 66, 66), (56, 60, 60))
    audit(others + small + valid)
    # Both edits keep the gap at nine and preserve all three column winners.
    # The second also keeps both row sums, moving two unplanned columns.
    shifted = large((54, 66, 66), (57, 60, 60))
    scrambled = large((53, 67, 65), (56, 61, 59))
    for wrong in (shifted, scrambled):
        with pytest.raises(ValueError, match="gap intervention"):
            audit(others + small + wrong)
    with pytest.raises(ValueError, match="Changed evidence"):
        audit(others + small + shifted[:1] + valid[1:])
    with pytest.raises(ValueError, match="odd-column winner"):
        audit(others + small + large((57, 64, 64), (56, 60, 60)))
    with pytest.raises(ValueError, match="common-column difference"):
        audit(others + small + large((53, 69, 63), (56, 60, 60)))
