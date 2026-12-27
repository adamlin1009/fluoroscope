"""Test the offline article and all report families on a fresh synthetic run."""

from pathlib import Path
from zipfile import ZipFile
import json

import pytest

from studies.review_or_resample.tests import test_integrated as rehearsal

from .diagnostics import extra
from .disclosure import restrict, vet
from .evidence import Evidence, SOURCES, load_file, point, interval
from . import figures, web, tables


@pytest.fixture(scope="module")
def dummy(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("invented")
    with pytest.MonkeyPatch.context() as mp:
        rehearsal.test_all(mp, tmp)
    raw = {
        k: load_file(tmp / d / (k + (".json" if k.startswith("audit_") else ".json.xz")))
        for k, d in SOURCES.items()
    }
    limited, _ = restrict(raw)
    vet(limited)
    raw["technical"] = load_file(tmp / "public" / "technical.json")
    rows = [
        json.loads(line) for line in (tmp / "join" / "decisions.jsonl").read_text().splitlines()
    ]
    raw["diagnostics"] = extra(rows, raw["routing"])
    limited["technical"] = raw["technical"]
    limited["diagnostics"] = raw["diagnostics"]
    return Evidence(limited).validate()


def test_numeric_packet(dummy, tmp_path):
    from .build import archive

    out = tmp_path / "tables"
    counts = tables.export(dummy, out)
    assert counts["review_or_resample"] == 27
    assert counts["value_or_risk"] == 108
    assert counts["replication"] == 8
    assert counts["reliability"] > 0
    assert interval(None) == "—"
    assert point([0.0, None, None]) == 0
    sources = {p.name: p for p in out.iterdir()}
    packet = archive(sources)
    assert packet == archive(sources)
    p = tmp_path / "tables.zip"
    p.write_bytes(packet)
    with ZipFile(p) as f:
        for name in f.namelist():
            assert "fake-" not in f.read(name).decode()
    old = dummy.raw["audit_main"]["panel_correct_pp"][0]
    try:
        dummy.raw["audit_main"]["panel_correct_pp"][0] += 0.01
        with pytest.raises(ValueError, match="X1"):
            dummy.validate()
    finally:
        dummy.raw["audit_main"]["panel_correct_pp"][0] = old


def test_figures_and_article(dummy, tmp_path):
    figures.render(dummy, tmp_path, ("pdf",))
    for name in figures.ART:
        pdf = (tmp_path / f"{name}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF-") and b"/Subtype /Image" not in pdf
    copy = dict.fromkeys(
        "intro panel panel_control routing unanimity swaps whitebox verdict limits".split(),
        "Illustrative <only>",
    )
    out = tmp_path / "index.html"
    web.render(dummy, out, copy)
    html = out.read_text()
    assert interval(dummy.x1()) in html and interval(dummy.v1()) in html
    assert "&lt;only&gt;" in html and "<only>" not in html
    assert "fake-" not in html
    assert "file://" not in html
    assert html.count('href="paper.pdf"') == 2
    fallback = tmp_path / "no-paper.html"
    web.render(dummy, fallback, copy, include_paper=False)
    assert 'href="paper.pdf"' not in fallback.read_text()
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        if Path(p.chromium.executable_path).exists():
            browser = p.chromium.launch()
            try:
                check_browser(out, browser)
            finally:
                browser.close()


def check_browser(file: Path, browser):
    messages = []
    external = []
    page = browser.new_page(offline=True, viewport={"width": 1120, "height": 780})
    page.on("pageerror", lambda err: messages.append(str(err)))
    page.on("request", lambda r: external.append(r.url) if r.url.startswith("http") else None)
    page.goto(file.resolve().as_uri())
    assert page.evaluate("""() => {
        const ids = Array.from(document.querySelectorAll('[id]'), n => n.id);
        return new Set(ids).size === ids.length;
    }""")
    assert page.evaluate("""() => Array.from(document.querySelectorAll('.chart svg')).every(svg => {
        const ids = new Set(Array.from(svg.querySelectorAll('[id]'), n => n.id));
        const refs = Array.from(svg.querySelectorAll('use'), n => n.href.baseVal.slice(1));
        for (const node of svg.querySelectorAll('[clip-path]')) {
            refs.push(node.getAttribute('clip-path').slice(5,-1));
        }
        return refs.every(id => ids.has(id));
    })""")
    assert page.locator("#apolicies tr").count() == 13
    page.select_option("#aref", "gemma_alone")
    assert "gemma alone" in page.locator("#asummary").inner_text().lower()
    page.select_option("#aref", "sample6")
    assert page.locator("#btable tr").count() == 5
    assert page.locator("#trace tr").count() == 4
    page.locator("#example summary").click()
    assert "6/6 correct" in page.locator("#toyresult").text_content()
    assert "2/3 correct" in page.locator("#toyresult").text_content()
    page.locator("#rotate").click()
    assert "5/6 correct" in page.locator("#toyresult").text_content()
    assert "3/3 correct" in page.locator("#toyresult").text_content()
    page.locator("#missing").click()
    assert "2/6 deferred" in page.locator("#toyresult").text_content()
    page.locator("#toyA1").click()
    assert "6/6 correct" in page.locator("#toyresult").text_content()
    from itertools import product, permutations
    from hashlib import sha256

    # Independent exhaustive check in the same order as the browser, including omissions.
    def statuses():
        for ballots in product((-1, 0, 1), repeat=9):
            for order in (*permutations(range(3)), *((i, i, i) for i in range(3))):
                trio = [ballots[3 * i + j] for i, j in enumerate(order)]
                yield str(2 if min(trio) < 0 else int(trio.count(1) < 2))

    result = page.evaluate("""()=>{
      let ledger="";
      for(let id=0;id<3**9;id++){
        const g=Array.from({length:9},(_,j)=>Math.floor(id/3**(8-j))%3-1);
        const r=assignments(g);
        ledger+=r.review.concat(r.shared).map(s=>s.status).join("");
      }
      return ledger;
    }""")
    assert sha256(result.encode()).digest() == sha256("".join(statuses()).encode()).digest()
    for prefix in ("a", "b"):
        page.locator("#" + prefix + "loss").evaluate(
            "(x)=>{x.value=0;x.dispatchEvent(new Event('input'))}"
        )
        assert page.locator("#" + prefix + "pct").text_content() == "0%"
        assert "loss units" in page.locator("#" + prefix + "impact").text_content()
    # Scenario where fewer wrong answers trade off against lower coverage.
    page.evaluate("price('a','review','sample6',[600,100,300],[700,200,100])")
    assert "100.00 fewer" in page.locator("#aimpact").text_content()
    assert "50.0%" in page.locator("#aimpact").text_content()
    for key, option in (
        ("atask", "scitail"),
        ("awriter", "olmo"),
        ("aref", "stop5"),
        ("btask", "stints"),
        ("bwriter", "qwen"),
        ("brate", "100"),
    ):
        page.locator("#" + key).select_option(option)
    assert "0.00 [0.00, 0.00]" in page.locator("#bsummary").text_content()
    for prefix in ("a", "b"):
        page.locator("#" + prefix + "reset").click()
        assert page.locator("#" + prefix + "pct").text_content() == "100%"
        assert "Primary" in page.locator("#" + prefix + "summary").text_content()
    for w in (370, 390, 768, 900, 1100, 1440):
        page.set_viewport_size({"width": w, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert not external and not messages
    page.close()


def test_recompute_sufficient_moments(dummy):
    from .checks import verify, FIVE

    expected = dict.fromkeys(FIVE, 8)
    value = verify(dummy, expected)
    assert value["V1"]["point_pp"] == pytest.approx(dummy.v1()[0])
    with pytest.raises(ValueError, match="group count"):
        verify(dummy)
    cost = dummy.route("semtab")["curves"]["value"]["10"]
    old = cost["reviewed"]
    try:
        cost["reviewed"] += 0.01
        with pytest.raises(ValueError, match="Equal expected"):
            verify(dummy, expected)
    finally:
        cost["reviewed"] = old


def test_accounting_including_skipped_slots(dummy):
    from copy import deepcopy
    from .technical import reconcile, SIZE

    data = deepcopy(dummy.raw["technical"])
    sizes = {t: (24 if t == "stints" else 8) for t in SIZE}
    parts = {c: n // 4 for c, n in sizes.items()}
    jobs, total, _ = reconcile(data, sizes, parts)
    assert total["skipped"] > 0
    assert set(jobs) == set(data["work"])
    fixed = data["work"]["evaluation_gemma"]["by_task"]["stints/fixed"]
    fixed["skipped"] = fixed.get("skipped", 0) + 1
    with pytest.raises(ValueError, match="opportunities"):
        reconcile(data, sizes, parts)


def test_availability_table(dummy):
    from .technical import all_calls, availability

    data = dummy.raw["technical"]
    cells = list(availability(data))
    assert len(cells) == 12
    for row in cells:
        for n in (3, 6):
            w, r, c, a = (
                row[f"{k}_{n}"]
                for k in ("writer_incomplete", "reader_only", "complete", "rescued_grid")
            )
            assert 0 <= a <= r
            assert w + r + c == row["inputs"]
            assert row[f"valid_single_text_{n}"] + row[f"valid_all_distinct_{n}"] <= r + c
        assert row["eligible"] == row["reader_only_3"] + row["complete_3"]
    calls = list(all_calls(data))
    assert len({tuple(row[k] for k in ("phase", "model", "task", "role")) for row in calls}) == len(
        calls
    )
    for row in calls:
        assert row["calls"] == sum(row[k] for k in ("chains", "retry", "constrained", "step_two"))
    assert sum(row["calls"] for row in calls) == data["totals"]["calls"]
    assert sum(row["usd"] for row in calls) == pytest.approx(data["totals"]["hot_usd"])
