"""Optional browser check of all 24 fixed-archive states against the actual CSVs."""

import argparse
import csv
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path("docs/research/judge-ties")


def read(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


def numbers(text):
    return [float(z) for z in re.findall(r"[-+]?\d*[.]\d+", text.replace("−", "-"))]


def agrees(values, expected, tol=0.000501):
    assert len(values) == len(expected), (values, expected)
    for x, y in zip(values, expected, strict=True):
        assert abs(x - y) < tol, (x, y)


def states(page):
    result = read("results/summary.csv")
    parts = read("results/breakdown.csv")
    for src in ("rb2", "shp"):
        page.locator(f'[data-source="{src}"]').click()
        joint = read(f"sensitivity/{src}/joint.csv")
        for row in result:
            if row["group"] != "all" or row["source"] != src:
                continue
            b = row["budget"]
            page.locator(f'[data-budget="{b}"]').click()
            for method in ["weighted", "delegate", "cheap"]:
                page.locator(f'[data-method="{method}"]').click()
                assert page.locator("button[aria-pressed=true]").count() == 3
                gap = float(row[method]) - float(row["single"])
                calls = float(row[method + "_calls"])
                values = page.locator(".rule[aria-pressed=true]").inner_text()
                agrees(numbers(values), [gap, float(row[method]), calls], 0.00501)
                for key, x, axis, low, high in [
                    ("_vs_single", gap, "agreement", -1.2, 0.8),
                    ("_extra_calls", calls - 1, "overhead", 0, 1.5),
                ]:
                    sel = page.locator("#" + axis)
                    want = [x]
                    if b in ("25", "all"):
                        r = next(
                            v
                            for v in joint
                            if v["budget"] == b
                            and v["metric"] == method + key
                            and v["group"] == "all"
                        )
                        want.extend([float(r["low"]), float(r["high"])])
                        assert sel.locator(".limit").count() == 1
                        position = sel.locator(".limit").evaluate(
                            "e=>[parseFloat(e.style.left),parseFloat(e.style.width)]"
                        )
                        agrees(
                            position,
                            [
                                100 * (want[1] - low) / (high - low),
                                100 * (want[2] - want[1]) / (high - low),
                            ],
                        )
                    else:
                        assert sel.locator(".limit").count() == 0
                        assert (
                            "Point estimates only"
                            in page.locator("#precision").inner_text()
                        )
                    agrees(numbers(sel.locator("b").inner_text()), want)
                    center = sel.locator(".mid").evaluate("e=>parseFloat(e.style.left)")
                    agrees([center], [100 * (x - low) / (high - low)])
                group = [r for r in parts if r["source"] == src and r["budget"] == b]
                assert len(group) == 3
                for i, g in enumerate(group):
                    observed = numbers(page.locator("tbody tr").nth(i).inner_text())
                    agrees(observed[:1], [100 * float(g["fraction"])], 0.00501)
                    agrees(
                        observed[1:],
                        [
                            float(g[method + "_vs_single"]),
                            float(g[method + "_extra_calls"]),
                        ],
                    )
                agrees(
                    numbers(page.locator("tfoot").inner_text()), [100, gap, calls - 1]
                )
                agrees(
                    numbers(page.locator("#limitNote").inner_text()),
                    [1 + float(group[2]["fraction"]), calls],
                )
                observed = numbers(page.locator("#extra").text_content())
                agrees(
                    observed,
                    [
                        float(row[method]) - float(row["majority"]),
                        float(row[method]) - float(row["ridge"]),
                        float(row["best_erm"]) - float(row["single"]),
                    ],
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html", type=Path, default=ROOT / "figures/index.html")
    p.add_argument("--screens", type=Path)
    args = p.parse_args()
    if args.screens:
        args.screens.mkdir(parents=True)
    with sync_playwright() as api:
        browser = api.chromium.launch()
        page = browser.new_page()
        issues = []
        page.on("pageerror", lambda err: issues.append(str(err)))
        page.on(
            "request",
            lambda r: None if r.url.startswith("file:") else issues.append(r.url),
        )
        page.goto(args.html.resolve().as_uri())
        states(page)
        page.locator('[data-budget="25"]').press("Enter")
        assert (
            page.locator('[data-budget="25"]').get_attribute("aria-pressed") == "true"
        )
        page.locator("summary").press("Space")
        assert page.locator("#extra").is_visible()
        for w in [
            320,
            355,
            360,
            370,
            390,
            430,
            480,
            610,
            750,
            760,
            761,
            820,
            900,
            901,
            1024,
            1180,
        ]:
            page.set_viewport_size({"width": w, "height": 880})
            for src in ("rb2", "shp"):
                page.locator(f'[data-source="{src}"]').click()
                for key in ("weighted", "cheap"):
                    page.locator(f'[data-method="{key}"]').click()
                    bad = page.evaluate(
                        """()=>Array.from(document.querySelectorAll("html,body,main,header,table,.rule,.measure,.controls,.segment,section,.ruler")).filter(e=>e.scrollWidth>e.clientWidth+1).map(e=>[e.tagName,e.className,e.scrollWidth,e.clientWidth])"""
                    )
                    assert not bad, (w, src, key, bad)
            if args.screens and w in [390, 1180]:
                page.screenshot(path=args.screens / f"{w}.png", full_page=True)
        assert not issues, issues
        browser.close()
    print(
        "Verified 24 vote choices, group contributions, intervals, plotted marks, 16 widths, keyboard access and offline operation."
    )


if __name__ == "__main__":
    main()
