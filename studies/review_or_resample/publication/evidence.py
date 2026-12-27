"""Readers for published aggregates. No study worker, private directory or key is needed."""

import hashlib
import json
import lzma
import math
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
X = HERE.parent
V = X.parent / "review_value"
ROOT = X.parents[1]
TASK = dict(
    tabfact="TabFact",
    boolq="BoolQ",
    semtab="SEM-TAB-FACTS",
    scitail="SciTail",
    ruletaker="RuleTaker",
    stints="Stints",
)
NEW = ("semtab", "scitail", "ruletaker")
FIVE = ("tabfact", "boolq", *NEW)
WRITER = dict(qwen="Qwen", olmo="OLMo", equal_writers="Both")
RATES = ("1", "5", "10", "20", "50", "100")
SOURCES = dict(
    panel="x",
    reference="x",
    cost="x",
    swaps="x",
    explanation="x",
    references="x",
    routing="v",
    sensitivity="v",
    audit_main="x",
    audit_panel="x",
    audit_explanation="x",
    audit_independent_stream="x",
    audit_cost="x",
    audit_routing="v",
)
ACTIONS = {
    "writer1": "One writer sample",
    "writer3": "Keep three",
    "stop5": "Stop at three matching",
    "sample5": "Two more samples",
    "sample6": "Three more samples",
    "review": "Distributed review",
    "fresh_panel": "Unaided panel",
    "one_expert": "Unaided Phi",
    "fresh_llama": "Unaided Llama",
    "fresh_gemma": "Unaided Gemma",
    "fresh_mistral": "Unaided Mistral",
    "random": "Random review",
    "always_review": "Always distribute",
    "always_shared": "One shared draft",
    "panel_alone": "Panel alone",
    "expert_alone": "Phi alone",
}
ROUTES = {
    "risk": "Error risk",
    "value": "Review value",
    "confidence": "Log confidence",
    "disagreement": "Split first",
    "random": "Random",
    "lexical": "Lexical distance",
    "semantic": "Semantic distance",
    "component_value": "Transitions",
    "correction": "Correction",
    "srr": "Signed rescue",
    "srr_adjusted": "Adjusted rescue",
    "rescue_only": "Rescue only",
    "oracle": "Oracle",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_file(path):
    raw = path.read_bytes()
    return json.loads(lzma.decompress(raw) if path.suffix == ".xz" else raw)


def close(x, y, label, tol=1e-8):
    if not math.isclose(x, y, abs_tol=tol, rel_tol=1e-11):
        raise ValueError(f"{label} disagrees: {x} versus {y}")


def ci_equal(x, y, label):
    for a, b in zip(x, y, strict=True):
        if a is None and b is None:
            continue
        close(a, b, label)


def point(x):
    if x is None:
        return None
    return x[0] if isinstance(x, (list, tuple)) else x


def scale(x, factor):
    if x is None:
        return None
    return [None if v is None else factor * v for v in x]


def number(x, d=2, signed=False):
    if x is None:
        return "—"
    if abs(x) < 0.5 * 10 ** (-d):
        x = 0
    return format(x, f"{'+' if signed and x else ''}.{d}f").replace("-", "−")


def interval(x, d=2, signed=True):
    if x is None or x[0] is None:
        return "—"
    return f"{number(x[0], d, signed)} [{number(x[1], d)}, {number(x[2], d)}]"


@dataclass
class Evidence:
    raw: dict

    def panel(self, task="five_task", writer="equal_writers", bank="all20"):
        t = self.raw["panel"]
        w = t["by_task"][task]["writers"] if task in TASK else t["suites"][task]
        return w[writer][bank]

    def work(self, task="five_task", writer="equal_writers", bank="all20"):
        t = self.raw["cost"]
        w = t["by_task"][task]["writers"] if task in TASK else t["macro"][task]
        return w[writer][bank]

    def decomposition(self, task="five_task", writer="equal_writers"):
        t = self.raw["explanation"]
        return (t["by_task"][task] if task in TASK else t["five_task"])[writer]

    def route(self, task="new", writer="olmo"):
        t = self.raw["routing"]
        return t["by_task" if task in TASK else "macro"][task][writer]

    def consensus(self, task, writer):
        """Directions of conditioning, then results for a new within-stratum quota."""
        r = self.route(task, writer)
        u = r["strata"]["unanimous"] or {"n": 0, "errors": 0}
        d = r["strata"]["split"] or {"n": 0, "errors": 0}
        failures = u["errors"] + d["errors"]
        close(u["n"] + d["n"], r["valid"], "All valid starts assigned")
        close(failures, r["inputs"] * r["never"]["wrong"], "Writer errors")
        out = dict(
            valid=r["valid"],
            unanimous=u["n"],
            errors=failures,
            unanimous_errors=u["errors"],
            unanimous_given_error_pct=100 * u["errors"] / failures if failures else None,
            error_given_unanimous_pct=100 * u["errors"] / u["n"] if u["n"] else None,
        )
        for rule in ("value", "risk"):
            raw = r["sensitivity_10_pp"]["unanimous"].get(rule + "_net")
            if u["n"]:
                close(raw[0], 100 * u["fixed_10"][rule]["net"], "Within unanimity")
            out[rule + "_gain_pp"] = raw
        return out

    def x1(self, task="five_task", writer="equal_writers", bank="all20", ref="sample6"):
        return self.panel(task, writer, bank)["review_minus"][ref]["correct"]

    def v1(self, task="new", writer="olmo", budget="10", ref="risk"):
        return self.route(task, writer)["contrasts_pp"][str(budget)]["value_minus_" + ref]

    def validate(self):
        """Check printed units, signs, denominators and task weights against estimates."""
        main = self.raw["audit_main"]
        ci_equal(self.x1(), main["panel_correct_pp"], "X1")
        ci_equal(self.v1(), main["transfer_correct_pp"], "V1")
        close(self.x1()[0], sum(self.x1(c)[0] for c in FIVE) / 5, "X1 weights")
        close(self.v1()[0], sum(self.v1(c)[0] for c in NEW) / 3, "V1 weights")
        for c in (*FIVE, "five_task"):
            for w in WRITER:
                x = self.panel(c, w)
                for p, record in x["policies"].items():
                    close(sum(record[m][0] for m in ("correct", "wrong", "defer")), 100, c + w + p)
                d = self.decomposition(c, w)
                close(
                    self.x1(c, w)[0],
                    d["review_minus_fresh_panel"]["net"][0]
                    + d["fresh_panel_minus_sample6"]["net"][0],
                    "Panel identity",
                )
                for p in ("sample6", "writer3", "fresh_panel"):
                    z = d["review_minus_" + p]
                    ci_equal(z["net"], self.x1(c, w, ref=p), "X1 components")
                    if p == "writer3":
                        close(
                            z["net"][0],
                            z["rescued"][0] - z["spoiled"][0] - z["correct_deferred"][0],
                            "Writer transition flows",
                        )
                    else:
                        close(
                            z["net"][0],
                            sum(z[k][0] for k in ("both_issued", "left_only", "right_only")),
                            "Issuance decomposition",
                        )
        for c in (*FIVE, "stints", "new", "old", "published"):
            for w in ("qwen", "olmo"):
                r = self.route(c, w)
                for b in RATES:
                    close(
                        self.v1(c, w, b)[0],
                        r["gain_pp"][b]["value"][0] - r["gain_pp"][b]["risk"][0],
                        "Ranking comparison",
                    )
                for label, row in r["operating_10"].items():
                    total = 0 if label == "value_minus_risk" else 1
                    close(
                        sum(row[a][0] for a in ("correct", "wrong", "defer")), total, c + w + label
                    )
                    close(
                        row["net"][0],
                        row["corrected"][0] - row["spoiled"][0] - row["lost"][0],
                        "Transition flows",
                    )
                ci_equal(
                    self.v1(c, w),
                    scale(r["operating_10"]["value_minus_risk"]["correct"], 100),
                    "V1 correct units",
                )
                close(self.v1(c, w, "100")[0], 0, "Full eligibility invariant")
        return self


def load():
    """Pin both primary reports to one public receipt. Fail closed if a file changed."""
    manifest = load_file(X / "results/manifest.json")
    if set(manifest["reports"]) != SOURCES.keys() or (manifest["seed"], manifest["resamples"]) != (
        730109,
        10000,
    ):
        raise ValueError("Incomplete aggregate release")
    raw = {}
    for key, loc in SOURCES.items():
        suffix = ".json" if key.startswith("audit_") else ".json.xz"
        path = (X if loc == "x" else V) / "results" / (key + suffix)
        if digest(path) != manifest["reports"][key]:
            raise ValueError("File changed " + key)
        raw[key] = load_file(path)
    if raw["audit_main"] != manifest["signed_intervals"]:
        raise ValueError("Invalid primary summary")
    raw["technical"] = load_file(X / "predictions/technical.json")
    raw["diagnostics"] = load_file(X / "results/diagnostics.json")
    ci_equal(
        raw["diagnostics"]["equal_task_pp"]["review"],
        raw["routing"]["primary_pp"],
        "Supplementary recount",
    )
    return Evidence(raw).validate()
