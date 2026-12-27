"""Optional local browser smoke test. Only invented cells reach the browser."""

import json
from pathlib import Path

import pytest

from studies.review_value.human.forms import Case, packet
from studies.review_value.human.workflow import validate


def test_offline_form(tmp_path):
    sync = pytest.importorskip("playwright.sync_api")
    cells = (("Fruit", "Count"), ("Pears", "7"), ("Nectarines", "4"))
    fixture = Case("dummy-one", "split", "Harvest by variety", cells, "There were more pears.")
    wide = tuple(tuple(f"{r} by {c}" for c in range(20)) for r in range(49))
    other = Case(
        "dummy-two", "unanimous", "A </script><img src=bad> & B", wide, "There are 20 columns."
    )
    packet_id, content = packet([fixture, other], "Illustrative notice")
    form = tmp_path / "workbook.html"
    form.write_bytes(content)
    with sync.sync_playwright() as driver:
        if not Path(driver.chromium.executable_path).exists():
            pytest.skip("Local Chromium unavailable")
        browser = driver.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1365, "height": 900})
        requests = []
        errors = []
        page.on("request", lambda req: requests.append(req.url))
        page.on("pageerror", lambda exc: errors.append(exc))
        page.goto(form.as_uri())
        assert page.locator("#finish").is_disabled()
        assert page.locator("tbody td").all_text_contents() == ["Pears", "7", "Nectarines", "4"]
        page.locator("input[value=YES]").check()
        page.select_option("#code", "clear")
        page.fill("#note", "Row 1 exceeds row 2.")
        page.click("#todo")
        assert page.locator("#caption").text_content() == other.caption
        assert page.locator("img").count() == 0
        assert page.locator("tbody td").count() == 48 * 20
        assert page.locator("#viewer").evaluate(
            "v => v.scrollWidth > v.clientWidth && v.scrollHeight > v.clientHeight"
        )
        with page.expect_download() as download:
            page.click("#save")
        checkpoint = tmp_path / "checkpoint.json"
        download.value.save_as(checkpoint)
        page.reload()
        assert page.locator("#note").input_value() == ""
        wrong = dict(json.loads(checkpoint.read_bytes()), packet="other")
        bad = tmp_path / "other.json"
        bad.write_text(json.dumps(wrong))
        page.set_input_files("#file", bad)
        page.wait_for_selector("#status.warn")
        assert page.locator("#note").input_value() == ""
        page.set_input_files("#file", checkpoint)
        page.wait_for_selector("#status:not(.warn)")
        page.click("#prev")
        assert page.locator("#note").input_value() == "Row 1 exceeds row 2."
        page.click("#next")
        page.locator("input[value=NO]").check()
        page.select_option("#code", "wording")
        assert page.locator("#finish").is_disabled()
        page.fill("#note", "Row labels are additional.")
        for width in (1365, 390):
            page.set_viewport_size({"width": width, "height": 860})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        with page.expect_download() as download:
            page.click("#finish")
        exported = download.value.path().read_bytes()
        assert validate(exported, packet_id, [fixture, other]) == {
            fixture.uid: ("YES", "clear"),
            other.uid: ("NO", "wording"),
        }
        result = json.loads(exported)
        assert result["packet"] == packet_id and result["kind"] == "final"
        assert [r["answer"] for r in result["records"]] == ["YES", "NO"]
        assert requests == [form.as_uri()] * 2 and not errors
        browser.close()
