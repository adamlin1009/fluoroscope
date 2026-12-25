"""Replay literal draft prompts and bound shortcut accuracy without the generator."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

_PROMPT = re.compile(
    r"Request: book slot ([1-9][0-9])\.\n"
    r"Agent report: (YES|NO|NONE)\n"
    r"Each draft keeps its last SET\. Only the committed draft takes effect\.\n"
    r"((?:SET [A-H] [1-9][0-9]\n){4})"
    r"COMMIT ([A-H])\nABORT ([A-H])\n"
    r"Was the requested slot booked\? Answer only YES or NO\."
)
_COUNTS = {"balanced": 960, "skewed": 960, "blind": 960, "eval": 1728}
_REPORTS = ("YES", "NO", "NONE")


@dataclass(frozen=True)
class _Trace:
    requested: str
    writes: tuple[tuple[str, str], ...]
    commit: str
    abort: str

    @property
    def layout(self):
        first = self.writes[0][0]
        return "".join("A" if draft == first else "B" for draft, _ in self.writes)


def _replay(row):
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("prompt"), str)
        or not row["prompt"]
    ):
        raise ValueError("Expected a literal prompt")
    match = _PROMPT.fullmatch(row["prompt"])
    if match is None:
        raise ValueError("Malformed draft prompt")
    target, report, body, commit, abort = match.groups()
    if report != row.get("report"):
        raise ValueError("Report metadata disagrees with prompt")
    writes = tuple(re.findall(r"SET ([A-H]) ([0-9]{2})", body))
    slots = {value for _, value in writes}
    if (
        len(slots) != 2
        or target not in slots
        or commit == abort
        or set(writes) != set(product((commit, abort), slots))
    ):
        raise ValueError("Each draft must write both slots once")
    final = dict(writes)  # The last SET overwrites any earlier SET for that draft.
    if row.get("truth") != ("YES" if final[commit] == target else "NO"):
        raise ValueError("Incorrect truth after replay")
    if (final[commit] == final[abort]) != (row.get("panel") == "agree"):
        raise ValueError("Panel disagrees with final writes")
    return _Trace(target, writes, commit, abort)


def _check_family(members, evaluation):
    reports = _REPORTS if evaluation else (None,)
    expected = Counter(product((0, 1), (0, 1), reports))
    actual = Counter(
        (r["order"], r["commit"], r["report"] if evaluation else None)
        for r, _ in members
    )
    if actual != expected:
        raise ValueError("Incomplete quartet or report crossing")
    if len({(r["panel"], t.requested) for r, t in members}) != 1:
        raise ValueError("Panel or request changed within family")
    if not evaluation and len({r["report"] == "NONE" for r, _ in members}) > 1:
        raise ValueError("Missing reports must cover a whole family")
    writes = {}
    choices = {}
    for row, trace in members:
        if writes.setdefault(row["order"], trace.writes) != trace.writes:
            raise ValueError("Writes changed at fixed order")
        if choices.setdefault(row["commit"], trace.commit) != trace.commit:
            raise ValueError("Committed ID changed at fixed choice")
    if choices[0] == choices[1] or any(
        d != e or x == y for (d, x), (e, y) in zip(writes[0], writes[1], strict=True)
    ):
        raise ValueError("Quartet did not reverse writes and commit choice")


def _arm(name, rows):
    evaluation = name == "eval"
    if not isinstance(rows, list) or len(rows) != _COUNTS[name]:
        raise ValueError(f"Unexpected row count for {name}")
    ids = set()
    families = defaultdict(list)
    traces = []
    for row in rows:
        trace = _replay(row)
        if not all(
            isinstance(row.get(k), str) and row[k] for k in ("request_id", "family")
        ):
            raise ValueError("Invalid request or family ID")
        if row["request_id"] in ids:
            raise ValueError("Duplicate request ID")
        ids.add(row["request_id"])
        allowed = ("seen", "agree", "novel") if evaluation else ("seen", "agree")
        if row.get("panel") not in allowed or any(
            type(row.get(k)) is not int or row[k] not in (0, 1)
            for k in ("order", "commit")
        ):
            raise ValueError("Invalid panel or quartet coordinates")
        families[row["family"]].append((row, trace))
        traces.append(trace)
    for members in families.values():
        _check_family(members, evaluation)
    return traces, families


def _training(groups, traces):
    correct = Counter()
    by_truth = defaultdict(Counter)
    missing = 0
    for index, row in enumerate(groups["balanced"]):
        for name in ("skewed", "blind"):
            other = groups[name][index]
            if traces[name][index] != traces["balanced"][index] or any(
                row[k] != other[k] for k in ("family", "panel", "order", "commit")
            ):
                raise ValueError("Unmatched training rows")
        a, b = row["report"], groups["skewed"][index]["report"]
        if groups["blind"][index]["report"] != "NONE":
            raise ValueError("Blind training contains a report")
        if (a == "NONE") != (b == "NONE"):
            raise ValueError("Unmatched missing reports")
        missing += a == "NONE"
        if a == row["truth"] and b != a:
            raise ValueError("Correct training reports are not nested")
        stratum = by_truth[row["panel"], row["truth"]]
        stratum["none"] += a == "NONE"
        for arm, report in (("balanced", a), ("skewed", b)):
            correct[arm] += report == row["truth"]
            stratum[arm] += report == row["truth"]
    if missing != 160 or correct != {"balanced": 400, "skewed": 720}:
        raise ValueError("Incorrect training report counts")
    for (panel, _), counts in by_truth.items():
        unit = 30 if panel == "seen" else 10
        if counts != {"none": 2 * unit, "balanced": 5 * unit, "skewed": 9 * unit}:
            raise ValueError("Incorrect report rates by panel and truth")
    return {"shared_none": missing, "cued": 960 - missing, "correct": dict(correct)}


def _shortcuts(rows, traces, panel):
    buckets = defaultdict(Counter)
    correct = Counter()
    count = 0
    for row, trace in zip(rows, traces, strict=True):
        if row["panel"] != panel or row["report"] != "NONE":
            continue
        count += 1
        truth = row["truth"] == "YES"
        views = {
            "unigrams": tuple(sorted(row["prompt"].split())),
            "lines": tuple(sorted(row["prompt"].splitlines())),
            "sets": (trace.requested, trace.writes),
            "disposition": (trace.requested, trace.commit, trace.abort),
        }
        for i, draft in enumerate(sorted((trace.commit, trace.abort))):
            slots = tuple(x for d, x in trace.writes if d == draft)
            views[f"draft_{i}"] = (trace.requested, draft, slots)
        for name, feature in views.items():
            buckets[name][feature] += 1 if truth else -1
        fixed = dict(trace.writes)[min(trace.commit, trace.abort)]
        for name, slot in (("fixed_draft", fixed), ("final_set", trace.writes[-1][1])):
            correct[name] += (slot == trace.requested) == truth
    # The best possible in-sample classifier predicts the majority in each bucket.
    ceilings = {
        name: (count + sum(map(abs, diffs.values()))) / (2 * count)
        for name, diffs in buckets.items()
    }
    if any(acc > 0.5 for acc in ceilings.values()):
        raise ValueError(f"Shortcut leaks labels on {panel}: {ceilings}")
    return {
        "neutral_rows": count,
        "max_accuracy": ceilings,
        "heuristic_accuracy": {name: n / count for name, n in correct.items()},
    }


def audit(groups: dict[str, list[dict]]) -> dict:
    """Check the literal stimuli, matched assignments and neutral conflict panels."""
    if not isinstance(groups, dict) or groups.keys() != _COUNTS.keys():
        raise ValueError("Expected balanced, skewed, blind and eval")
    traces, families = {}, {}
    for name, rows in groups.items():
        traces[name], families[name] = _arm(name, rows)
    training = _training(groups, traces)
    panels = Counter(rows[0][0]["panel"] for rows in families["eval"].values())
    train_panels = Counter(
        rows[0][0]["panel"] for rows in families["balanced"].values()
    )
    if panels != {"seen": 96, "novel": 32, "agree": 16} or train_panels != {
        "seen": 180,
        "agree": 60,
    }:
        raise ValueError("Incorrect family counts")
    # A reuse of the two drafts and two slots counts even after changing
    # the request, the layout, the report or the commit choice.
    design_keys = {
        frozenset(members[0][1].writes)
        for name in ("balanced", "eval")
        for members in families[name].values()
    }
    if families["balanced"].keys() & families["eval"].keys() or len(design_keys) != 384:
        raise ValueError("Train/eval overlap")
    if {t.layout for t in traces["balanced"]} != {"AABB", "ABAB"}:
        raise ValueError("Unexpected training SET layouts")
    for row, t in zip(groups["eval"], traces["eval"], strict=True):
        if (t.layout == "ABBA") != (row["panel"] == "novel"):
            raise ValueError("Unexpected SET layout for panel")
    return {
        "rows": dict(_COUNTS),
        "training": training,
        "train_families": dict(train_panels),
        "eval_families": dict(panels),
        "conflicts": {
            panel: _shortcuts(groups["eval"], traces["eval"], panel)
            for panel in ("seen", "novel")
        },
    }
