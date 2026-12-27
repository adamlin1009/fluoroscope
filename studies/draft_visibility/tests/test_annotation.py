"""Only artificial questions, answer records and identities enter these rehearsals."""

import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from studies.draft_visibility.annotation import display, packet, prepare, resolve, valid_return
from studies.draft_visibility.human_score import estimate
from studies.draft_visibility.sampling import Unit, order, project, allocate


def fake(i):
    return Unit(
        f"private-{i}",
        str(i),
        "scitail",
        "Evidence test\n\nPremise: A </script><img src=bad> is red.\n\nHypothesis: It is red.",
        (0, 240, 0),
        (180, 0, 60),
        240,
        180,
        240,
    )


def response(cases, role, choices):
    token, _ = packet(cases, role, "test")
    return dict(
        packet=token,
        kind="final",
        current=1,
        records=[
            dict(
                position=i,
                answer=choices[c.uid][0],
                code=choices[c.uid][1],
                note="L1 A is red in the invented item.",
            )
            for i, c in enumerate(cases, 1)
        ],
    )


def test_sampling():
    pop = [fake(i) for i in range(50)] + [
        replace(fake(i), splits=0, changes=0, switches=0, visible=(0, 240, 0))
        for i in range(50, 100)
    ]
    chosen, stats = allocate(pop, n=40)
    assert len(chosen) == 40 and sum(c.switches > 0 for c in chosen) == 30
    assert allocate(pop[::-1], n=40) == (chosen, stats)
    assert [r["pi"] for r in stats["strata"]] == [0.6, 0.2]


def test_projection():
    row = dict(drafts=[1, 1, 0, 0, 0, 1], reads=[[1, 1, 0, 0, 0, 1]] * 3, blind=[1, 1, 0])
    assert project([row])[0].tolist() == [6, 114, 0, 60, 60, 0, 108, 54, 54]
    row["blind"] = [1, 1, None]
    assert project([row])[0].tolist() == [6, 6, 108, 60, 60, 0, 108, 0, 108]


def test_ordered_and_referred(tmp_path):
    cases = [fake(i) for i in range(9)]
    args = (tmp_path, cases, {}, "test")
    forms, _ = prepare(*args, True)
    assert forms["first"][1] != forms["second"][1]
    for role, form in forms.items():
        ballot = {c.uid: ["YES", "clear"] for c in cases}
        ballot[cases[0].uid] = ["NO" if role == "second" else "YES", "clear"]
        ballot[cases[1].uid] = ["YES", "wording"]
        files = response(form[0], role, ballot)
        assert "private-" not in (tmp_path / role / "workbook.html").read_text()
        typed = json.dumps(files)
        for k, v in [
            ("kind", "checkpoint"),
            ("packet", "false"),
            ("records", files["records"][:-1]),
        ]:
            with pytest.raises(ValueError):
                valid_return(json.dumps(dict(files, **{k: v})).encode(), form)
        for failure in ["L93 Missing content there", "L1 short", "Missing citation"]:
            with pytest.raises(ValueError, match="citation"):
                valid_return(
                    typed.replace("L1 A is red in the invented item.", failure).encode(), form
                )
        (tmp_path / "returns" / (role + ".json")).write_text(typed)
    assert resolve(*args, "refer") == {"referrals": 2}
    with pytest.raises(ValueError, match="third"):
        resolve(*args, "seal")
    third = order(cases[:2], "third")
    (tmp_path / "returns/third.json").write_text(
        json.dumps(
            response(third, "third", {cases[0].uid: ["NO", "clear"], cases[1].uid: ["NO", "clear"]})
        )
    )
    proof = resolve(*args, "seal")
    assert proof["counts"] == dict(agreement=7, adjudicated=1, unresolved=1)
    assert resolve(*args, "verify") == proof
    readings = json.loads((tmp_path / "coordinator/dispositions.json").read_bytes())["results"]
    report = estimate(cases, cases, dict.fromkeys(readings, 1), readings)
    assert report["reference"]["D_minus_C_correct"] == pytest.approx(-1)
    assert report["human"]["adjudicated.low.D_minus_C_correct"]["estimate"] == pytest.approx(
        -1 + 1.75 / 9
    )
    assert report["human"]["adjudicated.high.D_minus_C_correct"]["estimate"] == pytest.approx(
        -1 + 3.5 / 9
    )
    (tmp_path / "returns/first.json").write_text(
        (tmp_path / "returns/first.json").read_text() + " "
    )
    with pytest.raises(ValueError):
        resolve(*args, "verify")


def test_all_samples_against_known_fixed_population():
    pop = [fake(i) for i in range(5)]

    def reading(i):
        a = "YES" if i > 1 else "NO"
        return dict(first=[a, "clear"], second=[a, "clear"], answer=a, status="agreement")

    data = {c.uid: reading(i) for i, c in enumerate(pop)}
    values = []
    for sample in combinations(pop, 3):
        a = estimate(pop, sample, {c.uid: 1 for c in pop}, {c.uid: data[c.uid] for c in sample})[
            "human"
        ]["first.low.D_minus_C_correct"]
        values.append((a["estimate"], a["design_se"] ** 2))
    points, var = np.array(values).T
    assert points.mean() == pytest.approx((-3 + 2 * 0.75) / 5)
    assert var.mean() == pytest.approx(points.var())


def test_scientific_table():
    c = replace(
        fake(1),
        task="semtab",
        text='Test\n\nCaption: Subject\n<table>\n<thead><tr><th colspan="2">Count</th></tr></thead><tbody><tr><td>One</td><td>1</td></tr></tbody></table>\nLegend: totals\n\nClaim: 1',
    )
    assert display(c)["rows"][0][0] == ["Count", True, 1, 2]
    assert display(c)["after"] == ["Legend: totals"]


def test_browser(tmp_path):
    sync = pytest.importorskip("playwright.sync_api")
    wide = (
        "Test\n\nCaption: Results\nTable (first row is the header, # separates columns):\n"
        + ("#".join("Col" for _ in range(18)) + "\n") * 21
        + "\nClaim: More."
    )
    cases = [fake(0), replace(fake(1), task="tabfact", text=wide)]
    key, html = packet(cases, "first", "test")
    path = tmp_path / "form.html"
    path.write_bytes(html)
    with sync.sync_playwright() as driver:
        if not Path(driver.chromium.executable_path).exists():
            pytest.skip("Chromium unavailable")
        browser = driver.chromium.launch()
        page = browser.new_page(offline=True)
        page.set_default_timeout(4000)
        events = []
        page.on("request", lambda o: events.append(o.url))
        page.on("pageerror", lambda exc: events.append(str(exc)))
        page.goto(path.as_uri())
        assert not page.locator("img").count()
        page.locator("input[value=YES]").check()
        page.select_option("#code", "clear")
        page.fill("#note", "L1 Artificial datum")
        page.click("#todo")
        assert page.locator("#body tr").count() == 21
        with page.expect_download() as d:
            page.click("#save")
        checkpoint = tmp_path / "checkpoint.json"
        d.value.save_as(checkpoint)
        page.reload()
        page.set_input_files("#file", checkpoint)
        page.wait_for_function(
            "document.getElementById('status').textContent.includes('Checkpoint loaded')"
        )
        page.locator("input[value=NO]").check()
        page.select_option("#code", "wording")
        page.fill("#note", "L24 Citation invalid")
        assert page.locator("#finish").is_disabled()
        page.fill("#note", "L3 Example sentence")
        for width in (1365, 390):
            page.set_viewport_size({"width": width, "height": 900})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        with page.expect_download() as d:
            page.click("#finish")
        vote = valid_return(d.value.path().read_bytes(), (cases, key, None))
        assert vote["private-1"] == ("NO", "wording")
        assert events == [path.as_uri()] * 2
        browser.close()


@pytest.mark.parametrize("group", ["A", "B"])
def test_coordinator_receiver(tmp_path, monkeypatch, group):
    from studies.draft_visibility import handoff as h
    from studies.review_value.human.forms import Case

    root = tmp_path / "kit"
    if group == "A":
        original = [
            Case(str(i), "split", "Fruit", (("Object", "Number"), ("Apple", str(i))), "A")
            for i in range(8)
        ]
        args = (root, original, "test")
        module = h.old
    else:
        args = (root, [fake(i) for i in range(8)], {}, "test")
        module = h.main
    module.prepare(*args, True)
    monkeypatch.setattr(h, "INDEX", {group: root})
    monkeypatch.setattr(h, "DEST", tmp_path / "distribute")
    monkeypatch.setattr(h, "originals", lambda g: (module, args))
    with pytest.raises(ValueError):
        h.stage(group, "refer")
    for role, n in zip(h.ROLES, "123", strict=True):
        if n == "3":
            r = h.stage(group, "refer")
            assert Path(r["give_only_to_third"]).is_file()
        form = h.load_form(group, role)
        votes = [
            dict(
                position=i + 1,
                answer="YES" if role != "second" else "NO",
                code="clear",
                note="L1 Synthetic case only.",
            )
            for i in range(len(form[0]))
        ]
        path = tmp_path / f"return{n}.json"
        path.write_text(json.dumps(dict(packet=form[1], current=1, kind="final", records=votes)))
        if n == "1":
            with pytest.raises(ValueError):
                h.receive(group + "2", path)
        assert h.receive(group + n, path)["items"] == 8
    assert h.stage(group, "seal") == h.stage(group, "verify")
    assert h.stage(group, "verify")["counts"] == {"adjudicated": 8}
