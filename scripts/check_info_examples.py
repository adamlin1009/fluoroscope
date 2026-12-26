"""Optional browser check of every state of the two exact examples."""

import argparse
from pathlib import Path

from info_examples import curves
from playwright.sync_api import sync_playwright


def fraction(x):
    return "1" if x == 1 else f"{x.numerator:,} / {x.denominator:,}"


def check(page, target):
    assert page.locator("#one").get_attribute("aria-pressed") == "true"
    assert page.locator("#amount").input_value() == "25"
    if target:
        page.screenshot(path=target / "desktop.png", full_page=True)
    page.locator("#arithmetic summary").click()
    for name in ("one", "three"):
        page.locator("#" + name).click()
        assert page.locator("#" + name).get_attribute("aria-pressed") == "true"
        for b, (n, v, local, s) in enumerate(curves(name)):
            page.locator("#amount").fill(str(b))
            display = page.evaluate("""() => {
                const nodes = ['vote', 'local', 'selected', 'vsSingle', 'vsLocal',
                               'count', 'draws', 'fractions', 'message'];
                const text = Object.fromEntries(nodes.map(k => [k, document.getElementById(k).innerText]));
                const dots = [...document.querySelectorAll('#plot circle')];
                const grid = [...document.querySelectorAll('#plot line')];
                const base = grid[2].y1.baseVal.value;
                const step = (base - grid[3].y1.baseVal.value) / 10;
                const x0 = grid[2].x1.baseVal.value;
                const len = grid[2].x2.baseVal.value - x0;
                text.coordinates = dots.map(p => [30 * (p.cx.baseVal.value - x0) / len,
                                                    (base - p.cy.baseVal.value) / step]);
                return text;
            }""")
            assert display["count"] == f"{b} / 30" and display["draws"] == f"{n:,}"
            assert display["message"]
            for key, x in [("vote", v), ("local", local), ("selected", s)]:
                pct = display[key].removesuffix("%")
                assert abs(float(pct.lstrip("<")) - 100 * x) <= 0.000501
                assert pct.startswith("<") == (x < 1 and pct.endswith("100.000"))
            assert display["fractions"].endswith(
                f"{fraction(v)} for voting, {fraction(s)} for picking one and {fraction(local)} for the local rule."
            )
            for (key, x), (index, plotted) in zip(
                [("vsSingle", s), ("vsLocal", local)],
                display["coordinates"],
                strict=True,
            ):
                printed = float(display[key].replace("−", "-"))
                assert abs(printed - 100 * (v - x)) < 0.000501
                assert abs(index - b) < 0.0001 and abs(plotted - 100 * (v - x)) < 0.0001
    page.locator("#reset").click()
    assert page.locator("#one").get_attribute("aria-pressed") == "true"
    page.locator("#amount").press("ArrowLeft")
    assert page.locator("#amount").input_value() == "24"
    box = page.locator("#plot").bounding_box()
    page.locator("#plot").click(position={"x": (box["width"] + 21) / 2, "y": 80})
    assert page.locator("#amount").input_value() == "15"
    page.locator("#three").click()
    page.locator("#amount").fill("25")
    page.locator("#arithmetic summary").click()
    for w in [320, 360, 390, 460, 620, 750, 751, 820, 910, 911, 1050, 1220]:
        page.set_viewport_size({"width": w, "height": 840})
        page.wait_for_function(
            "() => document.querySelector('#plot').viewBox.baseVal.width === document.querySelector('#plot').clientWidth"
        )
        assert page.evaluate("document.documentElement.scrollWidth") <= w
        assert page.evaluate("""() => [...document.querySelectorAll('table,.choices,.budget,#insight')]
        .every(el => el.scrollWidth <= el.clientWidth + 1)"""), w
        if target and w == 390:
            page.screenshot(path=target / "mobile.png", full_page=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--html",
        type=Path,
        default=Path("docs/research/local-information/figures/examples.html"),
    )
    cli.add_argument("--screens", type=Path, help="New directory for preview images.")
    args = cli.parse_args()
    if args.screens:
        args.screens.mkdir(parents=True)
    errors = []
    with sync_playwright() as api:
        browser = api.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1180, "height": 890})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda r: None if r.url.startswith("file:") else errors.append(r.url),
        )
        page.goto(args.html.resolve().as_uri())
        check(page, args.screens)
        browser.close()
    assert not errors, errors
    print(
        "Verified 62 states, exact fractions, plot points, 12 widths and offline controls."
    )


if __name__ == "__main__":
    main()
