"""Optional end-to-end check of the offline vote explorer with Playwright and Chromium."""

import argparse
import csv
from pathlib import Path

from playwright.sync_api import sync_playwright

home = Path("docs/research/monotone")
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument(
    "--screens", type=Path, help="Save desktop and mobile previews in a new directory."
)
cli.add_argument("--html", type=Path, default=home / "figures/explorer.html")
args = cli.parse_args()
target = args.screens
if target:
    target.mkdir(parents=True)
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(
        viewport={"width": 1100, "height": 860}, reduced_motion="reduce"
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            errors.append("network request made")
            if not r.url.startswith("file:")
            else None
        ),
    )
    page.goto(args.html.resolve().as_uri())
    if target:
        page.screenshot(path=target / "workbench.png", full_page=True)
    assert not errors, errors
    assert page.locator("#team option").count() == 462
    assert page.locator("#draw option").count() == 12
    assert page.locator("#rule option").count() == 4
    cases = page.evaluate("""()=>{
      let points=0;
      const masks=archive.patterns.map(seats=>seats.reduce((a,v)=>a+(1<<v),0));
      for(const t of archive.teams){
        for(const [n,w,list,ties] of t.draws){
          if(n.reduce((a,b)=>a+b,0)!==25||w.some((v,i)=>v>n[i])) throw Error("training rows");
          for(const mask of list) for(let word=0;word<32;word++){
            const v=Array.from({length:5},(_,i)=>(word>>i)&1);
            const maj=Number(v.reduce((a,b)=>a+b,0)>=3);
            const k=masks.indexOf(maj?31-word:word);
            const decision=maj^Number(k>=0&&Boolean((mask>>k)&1));
            const margin=archive.weights[mask].reduce((s,w,i)=>s+w*(2*v[i]-1),0);
            if(margin===0||decision!==Number(margin>0))throw Error("invalid weights");
            const [out,ask]=traverse(t.trees[mask],v);
            if(out!==decision||new Set(ask).size!==ask.length||ask.length>5)throw Error("bad verdict");
            points++;
          }
        }
      }
      return points;
    }""")
    assert cases == 462 * 12 * 4 * 32
    by_team = {
        (int(r["team"]), r["policy"]): r
        for r in csv.DictReader((home / "cost/teams.csv").open())
    }
    for t in (0, 11, 215, 461):
        page.locator("#team").select_option(index=t)
        table = page.locator("#stats").inner_text()
        for i, policy in enumerate(("monotone", "cheap", "single", "majority")):
            page.locator("#rule").select_option(index=i)
            page.locator("#draw").select_option(index=(t + i) % 12)
            choice = by_team[t, policy]
            cells = page.locator("#stats tr.chosen td")
            assert (
                abs(
                    float(cells.nth(1).inner_text()[:-1])
                    - float(choice["agreement_pct"])
                )
                < 0.00501
            )
            assert (
                abs(float(cells.nth(3).inner_text()) - float(choice["eval_adaptive"]))
                < 0.00501
            )
            previous = page.locator("#outcome").inner_text()
            if page.locator(".voter.skip").count():
                page.locator('.voter.skip button[aria-pressed="false"]').first.click()
                assert previous == page.locator("#outcome").inner_text()
            page.locator("#swap").click()
            assert previous != page.locator("#outcome").inner_text()
            assert page.locator("#stats").inner_text() == table
    page.locator("#cases summary").click()
    for i in range(15):
        page.locator("#patterns button").nth(i).click()
        assert page.locator("#patterns tr").nth(i).get_attribute("class") == "chosen"
    page.locator("#rule").select_option(index=0)
    for width in [320, 360, 390, 450, 540, 580, 780, 885, 920, 1150]:
        page.set_viewport_size({"width": width, "height": 800})
        info = page.evaluate(
            """()=>[document.body.scrollWidth, document.documentElement.scrollWidth]"""
        )
        if target and width == 390:
            page.screenshot(path=target / "workbench-mobile.png", full_page=True)
        assert max(info) <= width, (width, info)
    assert not errors, errors
    print(
        cases,
        "complete tree decisions checked. Links offline. Responsive layout, 15 splits and 16 method controls checked.",
    )
    browser.close()
