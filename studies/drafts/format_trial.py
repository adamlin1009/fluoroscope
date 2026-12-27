"""Paired technical fixture. Source text is invented and has no reference fields."""

import argparse
import subprocess
import sys
from collections import Counter

import prompts
from common import BASE, HERE, MODELS, digest, json_read, put, rank, seed
from prompts import content, render_task, request_order

ORIGINAL = (
    "Use exactly two lines. Give one short reason in at most 12 words on the first line. "
    "On the last line write exactly VERDICT YES or VERDICT NO. No other text."
)
TEMPLATE = (
    "Use exactly two lines. Replace {reason} with at most 12 words and {answer} with YES or NO. "
    "No other text.\nReason: {reason}\nVERDICT {answer}"
)
FIXTURES = [
    (
        "station#arrivals#departures\nMorrow#11#7\nDelta#13#14",
        "Morrow reported more arrivals than departures.",
    ),
    (
        "shop#staff#launch\nBrio#8#2020\nMalt#7#2023\nPine#9#2021",
        "The oldest shop has the smallest staff.",
    ),
    (
        "rank#name#stage 1#stage 2\n1#Mar#60#91\n2#Niah#62#80",
        "Both entrants improved from stage 1 to stage 2.",
    ),
    (
        "label#mass#color\nJun#101#blue\nNim#110#red\nPit#110#blue",
        "Exactly one blue item has a mass of 110.",
    ),
    ("shift#name#rooms\nAM#Ada#33\nPM#Abel#32\nNight#Devi#32", "Abel served more rooms than Devi."),
    (
        "year#coach#role\n2021#Ira#lead\n2022#Bea#deputy\n2023#Ken#lead",
        "Ira was lead for all three years.",
    ),
    (
        "The Trellis Fund was established in 1982 as the West Circle. It adopted its current title in 2006 when Lang retired.",
        "did the trellis fund have an earlier name",
    ),
    (
        "Scarlet docks first opened to freight. Only the northern pier permits passengers now. No ferries depart from its southern pier.",
        "do passenger ferries leave the southern pier",
    ),
    (
        "The Bright Association took over the warehouse from Harcourt in May. The association leases the annex from the town council.",
        "is the annex owned by the association",
    ),
    (
        "Village ordinances treat the yellow, white and blue trail markers alike. The council withdrew permission for red trail markers last year.",
        "are red trail markers still allowed in the village",
    ),
    (
        "A blue moon token is made from stamped copper. Its color comes from the stain left by a plant found on Bell Island.",
        "does the blue moon token contain copper",
    ),
    (
        "The original track was listed as eight miles. A winter detour reduced it to six. The old route was restored when the snow melted.",
        "was the winter track shorter than the old route",
    ),
]
ROOT = BASE / "runtime" / "format-trial"


def build(index, role, style):
    prompts.FORMAT = {"original": ORIGINAL, "template": TEMPLATE}[style]
    uid = f"invented-{index}"
    body, query = FIXTURES[index]
    if index < 6:
        src = (
            "Caption: Invented records\nTable (first row is the header, # separates columns):\n"
            + body
        )
        task = render_task("tabfact", src, query)
    else:
        task = render_task("boolq", "Article: Invented account\nPassage: " + body, query)
    if role == "qwen":
        return [(f"w{j}", content(task, writer=True), seed("draw", uid, j)) for j in range(3)]
    payloads = {
        "no": ("VERDICT NO",),
        "yes": ("VERDICT YES",),
        "blind": (),
        "d0": ("The stated details agree.\nVERDICT YES",),
        "d1": ("The description concerns a different case.\nVERDICT NO",),
        "d2": ("The relevant detail appears in the source.\nVERDICT YES",),
    }
    return [
        (k, content(task, advice=payloads[k]), seed("reader", uid, role, k))
        for k in request_order(uid, role)
    ]


def run(role):
    from engine import Engine
    from pilot import supply

    supply()
    eng = Engine(role)
    indexes = range(len(FIXTURES)) if role == "mistral" else [0, 6]
    styles = ["original", "template"] if role == "mistral" else ["template"]
    put(ROOT / role / "device.json", eng.info) if not (
        ROOT / role / "device.json"
    ).exists() else None
    for i in indexes:
        for style in sorted(styles, key=lambda s: rank("fixture", s, i)):
            target = ROOT / role / f"{i:02d}-{style}.json"
            if target.exists():
                continue
            supply()
            b = eng.batch("invented-" + str(i), build(i, role, style), role == "qwen")
            put(target, b)
            print(role, i, style, round(b["wall_s"], 2), "s", flush=True)


def tally():
    report = {}
    receipts = {}
    for role in MODELS:
        r = {}
        for style in ("original", "template") if role == "mistral" else ("template",):
            counter = Counter(requests=0, strict=0, layout=0, retry=0, invalid=0)
            active = 0.0
            for i in range(len(FIXTURES)) if role == "mistral" else [0, 6]:
                path = ROOT / role / f"{i:02d}-{style}.json"
                b = json_read(path)
                receipts[str(path.relative_to(ROOT))] = digest(path)
                active += b["wall_s"]
                for k, m, s in build(i, role, style):
                    c = b["calls"][k]
                    a = c["attempts"][0]
                    assert a["message"] == m and a["seed"] == s
                    counter["requests"] += 1
                    counter["strict"] += int(a["answer"] is not None)
                    counter["layout"] += int(c["layout"] is not None)
                    counter["retry"] += len(c["attempts"]) - 1
                    counter["invalid"] += int(c["vote"] is None)
            r[style] = dict(counter, active_s=active)
        report[role] = r
    a, b = [report["mistral"][k] for k in ("original", "template")]
    assert a["requests"] == b["requests"] == 72
    use = (
        10 * (b["strict"] - a["strict"]) >= 72
        and b["retry"] <= a["retry"]
        and b["invalid"] <= a["invalid"]
        and not any(report[m]["template"]["invalid"] for m in MODELS if m != "mistral")
    )
    packet = {"observations": report, "adopt_template": use, "raw_sha256": receipts}
    put(HERE / "format_trial.json", packet)
    print(report, "adopt", use)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=MODELS)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    if opts.worker:
        run(opts.worker)
    else:
        if not opts.check:
            for role in ("mistral", "qwen", "llama", "gemma"):
                subprocess.run([sys.executable, "-u", __file__, "--worker", role], check=True)
        tally()
