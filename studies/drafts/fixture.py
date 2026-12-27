"""Only fabricated material. Artifacts never enter the pilot."""

import os
import subprocess
import sys

from common import BASE, MODELS, put, seed
from prompts import content, render_task


def fixture(name):
    from engine import Engine, technical

    engine = Engine(name)
    print(name, engine.info["load_s"], flush=True)
    task = render_task(
        "tabfact",
        "Caption: Fictional kiosk\nTable (first row is the header, # separates columns):\nname#visitors\nAvo#6\nNoy#3",
        "Avo had more visitors than Noy.",
    )
    writer = name == "qwen"
    req = [
        (f"d{i}", content(task, writer, () if writer else (s,)), seed("synthetic", name, i))
        for i, s in enumerate(("VERDICT YES", "VERDICT NO", "Noy had three visitors.\nVERDICT NO"))
    ]
    if not writer:
        req.append(("blind", content(task), 22))
    x = engine.batch("fixture", req, writer)
    repeat = engine.batch("fixture", req, writer)
    cold = engine.batch("fixture", [req[0]], writer, True)
    result = {"info": engine.info, "batch": x, "repeat": repeat, "cold": cold}
    root = BASE / "runtime/fixture" / os.environ.get("TRIAL", "v1")
    put(root / (name + ".json"), result)
    print(
        "wall",
        round(x["wall_s"], 2),
        "stats",
        [
            (k, r["vote"], len(r["attempts"]), r["attempts"][0]["output_tokens"])
            for k, r in x["calls"].items()
        ],
        flush=True,
    )
    assert all(technical(v) == technical(repeat["calls"][k]) for k, v in x["calls"].items())
    print(
        "identical from cold",
        technical(x["calls"]["d0"]) == technical(cold["calls"]["d0"]),
        flush=True,
    )
    assert all(r["vote"] is not None for r in x["calls"].values())
    assert technical(x["calls"]["d0"]) == technical(cold["calls"]["d0"])
    if not writer:
        rev = engine.batch("fixture", list(reversed(req)))
        put(root / (name + "-reverse.json"), rev)
        assert all(technical(v) == technical(rev["calls"][k]) for k, v in x["calls"].items())


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for name in MODELS[1:]:
            subprocess.run([sys.executable, __file__, name], check=True)
    else:
        fixture(sys.argv[1])
