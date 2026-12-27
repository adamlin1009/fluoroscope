"""Render an offline reader for both studies. Inputs are approved aggregate reports."""

from io import StringIO
import json
import re

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from markupsafe import Markup
from matplotlib import pyplot as plt

from .evidence import HERE, RATES, TASK, WRITER, point, interval
from .figures import ART, style


def draw(e, name):
    fig = ART[name](e)
    text = StringIO()
    fig.savefig(text, format="svg", metadata={"Date": None, "Creator": "Research report"})
    plt.close(fig)
    raw = text.getvalue().split("<svg", 1)[1]
    # Inline SVGs share the enclosing document's identifier namespace.
    prefix = "plot-" + name + "-"
    raw = re.sub(r'(\bid="|(?:xlink:)?href="#|url\(#)', lambda m: m.group() + prefix, raw)
    raw = "\n".join(line.rstrip() for line in raw.splitlines())
    return Markup('<svg aria-hidden="true" focusable="false"' + raw)


def history(e):
    group = {}
    for t in ("five_task", "original_pair", "new_three", *TASK):
        for w in WRITER:
            view = e.panel(t, w)
            work = e.work(t, w)["policies"]
            out = {}
            for key in (
                "writer3",
                "review",
                "sample6",
                "stop5",
                "fresh_panel",
                "fresh_gemma",
                "one_expert",
                "always_review",
                "random",
                "panel_alone",
                "gemma_alone",
                "expert_alone",
                "writer1",
            ):
                data = view["policies"][key]
                out[key] = [
                    *(10 * point(data[v]) for v in ("correct", "wrong", "defer")),
                    work[key]["calls"],
                    work[key]["usd"] * 1000,
                    work[key]["tokens"],
                ]
            group[t + "/" + w] = {
                "raw": out,
                "arms": {
                    name: row["correct"]
                    for name, row in view["review_minus"].items()
                    if name in out
                },
                "split": view["rates"]["trigger"][0],
                "valid": view["rates"]["valid"][0],
            }
    return group


def quota(e):
    group = {}
    for t in ("new", "old", "published", *TASK):
        for w in ("qwen", "olmo"):
            r = e.route(t, w)
            vals = {}
            for b in RATES:
                out = {}
                for k in ("risk", "value", "disagreement", "confidence", "random"):
                    rs = r["absolute"][b]
                    out[k] = [
                        *[
                            point(rs[k + "_" + v]) * 1000
                            for v in ("correct", "wrong", "defer", "usd")
                        ],
                        r["gain_pp"][b][k],
                    ]
                vals[b] = {
                    "out": out,
                    "delta": e.v1(t, w, b),
                    "equal": r["cost_matched_pp"][b]["value_minus_risk"],
                    "oracle": r["gain_pp"][b]["oracle"],
                }
            group[t + "/" + w] = {
                "budget": vals,
                "trace": {
                    n: {
                        k: point(r["operating_10"][n][k]) * 1000
                        for k in (
                            "corrected",
                            "spoiled",
                            "lost",
                            "net",
                            "unanimous_corrected",
                            "unanimous_spoiled",
                            "unanimous_lost",
                            "unanimous_net",
                        )
                    }
                    for n in ("risk", "value")
                },
            }
    return group


def render(e, path, copy, *, include_paper=True):
    payload = json.dumps(
        {"decisions": history(e), "transfer": quota(e)}, allow_nan=False, separators=(",", ":")
    )
    if "<" in payload:
        raise ValueError("Unexpected markup in numeric summaries")
    env = Environment(
        loader=FileSystemLoader(str(HERE)),
        autoescape=select_autoescape(["html"]),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    style()
    data = env.get_template("article.html").render(
        copy=copy,
        include_paper=include_paper,
        tasks=TASK,
        svg=lambda name: draw(e, name),
        x=interval(e.x1()),
        v=interval(e.v1()),
        rates=RATES,
        payload=Markup(payload),
        calls=f"{e.raw['technical']['totals']['calls']:,}",
    )
    path.write_text(data, encoding="utf-8")
