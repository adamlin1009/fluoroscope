"""Verify the public pilot aggregates with Python 3.12, no models or private files.

Optionally reproduce every illustrated report page with --render NEW_DIRECTORY.
These checks cannot authenticate the underlying private generations.
"""

import argparse
import csv
import math
from itertools import permutations, product
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile

from common import HERE, READERS, TASKS, N, digest, encode, json_read, records, sha
from roster import PUBLIC
from seal import check


def read(name):
    return json_read(PUBLIC / name)


def table(name):
    with (PUBLIC / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def same(a, b):
    if not math.isclose(float(a), float(b), abs_tol=1e-11, rel_tol=1e-11):
        raise ValueError(f"Reported quantities disagree ({a} and {b})")


def rare_bound(count, total):
    """Reverse the binomial test with direct summation for these small samples."""
    if count == total:
        return 100 / 3
    lo, hi = 0.0, 1.0
    for _ in range(60):
        q = (lo + hi) / 2
        prob = math.fsum(
            math.comb(total, j) * q**j * (1 - q) ** (total - j) for j in range(count + 1)
        )
        if prob < 0.05:
            hi = q
        else:
            lo = q
    return 100 / 3 * hi


def check_files():
    seal = check()
    old = json_read(HERE / "frozen/v1.json")
    retired = json_read(HERE / "results/v1/quarantine.json")
    archive = HERE / "frozen/v1.code.zip"
    assert digest(archive) == retired["archive"]
    with ZipFile(archive) as z:
        assert sha(z.read("frozen/v1.json")) == retired["seal"]
        assert all(sha(z.read(k)) == v for k, v in old["files"].items())
    assert all(read(n + ".json")["freeze"] == seal for n in ("tiny", "rest", "sizes", "pooled"))
    membership = set()
    for k, r in json_read(HERE / "intake.json")["splits"].items():
        roster = HERE / "rosters" / k
        assert digest(roster) == r["roster_sha256"]
        for item in records(roster):
            assert set(item) == {"id", "group", "task_sha256"} and item["group"] not in membership
            membership.add(item["group"])
    assert len(membership) == json_read(HERE / "source_check.json")["documents"]
    m = read("manifest.json")
    s = read("sizes.json")
    choice = read("choice.json")
    assert m["seal"] == s["freeze"] == seal
    assert m["protocol_sha256"] == digest(HERE / "protocol.md")
    assert m["dependencies_sha256"] == digest(HERE / "uv.lock")
    assert m["source_sha256"] == digest(HERE / "intake.json")
    assert m["model_revisions_sha256"] == digest(HERE / "models.json")
    for model, checksum in m["model_files_sha256"].items():
        assert checksum == digest(HERE / "checksums" / (model + ".json"))
    assert m["sizes_sha256"] == choice["sizes_sha256"] == digest(PUBLIC / "sizes.json")
    assert m["choice_sha256"] == digest(PUBLIC / "choice.json")
    assert s["stage"] == digest(PUBLIC / "rest.json")
    assert m["roster_locked_at"] == s["recorded_before_label_access"]
    assert m["roster_locked_at"] < m["selection_opened_at"] <= m["selection_saved_at"]
    assert m["selection_saved_at"] == choice["selected_at"]
    for stage in ("tiny", "rest"):
        if read(stage + ".json")["review_required"]:
            review = read(stage + ".diagnosis.json")
            assert review["stage_sha256"] == digest(PUBLIC / (stage + ".json"))
            assert review["format_check_sha256"] == digest(
                PUBLIC / (stage + ".technical-check.json")
            )
            assert review["reviewed_at"] < m["roster_locked_at"]
            assert (
                digest(PUBLIC / (stage + ".diagnosis.json"))
                == m["technical_reviews"][stage]["sha256"]
            )
    totals = [sum(choice["counts"][k][i] for k in TASKS) for i in range(3)]
    for actual, k in zip(choice["equal_mean"], totals, strict=True):
        same(actual, k / (N * 2))
    assert m["pooled_reader"] == choice["selected"] == READERS[totals.index(max(totals))]
    print("Both seals, disjoint allocations and order of operations verified.")


def pattern_counts(hist):
    """Recount from equivalence classes alone, with all missing cells expanded."""
    counts = {
        "cases": 0,
        "possible": 0,
        "sixths": 0,
        "squared_sixths": 0,
        "width": 0,
        "varying": [0] * 4,
        "magnitudes": [0] * 3,
    }
    for key, freq in hist.items():
        assert type(freq) is int and freq > 0 and len(key) == 9 and set(key) <= set("01x")
        assert key == min(
            "".join("".join(key[3 * r + c] for c in cols) for r in rows).translate(mask)
            for mask in ({}, str.maketrans("10", "01"))
            for rows in permutations(range(3))
            for cols in permutations(range(3))
        )
        shifts = []
        for missing in product("01", repeat=key.count("x")):
            feed = iter(missing)
            bits = [int(next(feed) if x == "x" else x) for x in key]

            def panel(a, b, c, bits=bits):
                return bits[a] + bits[b + 3] + bits[c + 6] >= 2

            shared = sum(panel(i, i, i) for i in range(3))
            separate = sum(panel(*j) for j in permutations(range(3)))
            shifts.append(separate - 2 * shared)
        worst = max(map(abs, shifts))
        assert worst <= 2
        counts["cases"] += freq
        counts["possible"] += freq * int(worst != 0)
        counts["sixths"] += freq * worst
        counts["squared_sixths"] += freq * worst**2
        counts["width"] += freq * (max(shifts) - min(shifts))
        if "x" not in key:
            varying = sum(len(set(key[i : i + 3])) > 1 for i in (0, 3, 6))
            assert varying >= 2 or worst == 0
            counts["varying"][varying] += freq
            counts["magnitudes"][worst] += freq
    return counts


def verify_task(task):
    sizes = read("sizes.json")["results"][task]
    p = sizes["plan"]
    direct = read("independent.json")["sources"][task]
    opportunities = read("opportunity.json")[task]
    summary = read("technical.json")["tasks"][task]
    receipt = read("rest.json")["stats"][task]
    proposed = PUBLIC / (task + ".proposed.jsonl")
    bank = list(records(HERE / "rosters" / "future" / (task + ".jsonl")))
    recounted = pattern_counts(read("anonymous_counts.json")[task])
    for k in ("cases", "sixths", "squared_sixths"):
        assert recounted[k] == direct[k]
    assert recounted["possible"] == opportunities["any_completion"]["events"]
    assert recounted["magnitudes"] == summary["planning"]["absolute_counts"]
    assert recounted["varying"] == p["varying_readers"]
    same(100 * recounted["width"] / (6 * N), summary["planning"]["completion_width_pp"])
    assert digest(PUBLIC / (task + ".reference.json")) == sizes["reference_checksum"]
    n = direct["cases"]
    assert n == p["groups"] == receipt["items"] == N
    assert receipt["items"] - receipt["incomplete"] == p["complete"] == direct["complete"]
    assert direct["nonzero"] == p["nonzero_complete"] == opportunities["sum"]["mobile"]
    assert p["at_least_two"] == sum(p["varying_readers"][2:]) == opportunities["sum"]["two_change"]
    assert sum(p["varying_readers"]) == p["complete"]
    assert all(summary["planning"][k] == v for k, v in p.items())
    same(100 * direct["sixths"] / (6 * n), p["pilot_absolute_effect_ceiling_pp"])
    moment = min(1 / 9, direct["squared_sixths"] / (36 * n) + math.sqrt(math.log(20) / (2 * n)) / 9)
    same(moment, p["pilot_rms_upper"] ** 2)
    z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)
    requested = max(1200, 100 * math.ceil(z * z * moment / (100 * 0.01**2)))
    planned = min(4000, len(bank), requested)
    assert requested == p["requested_fresh_groups"] and planned == sizes["size"] == summary["fresh"]
    same(100 * z * math.sqrt(moment / planned), p["approx_mde_pp_at_plan"])
    same(
        100 * z * math.sqrt(moment / (planned * p["complete"] // n)),
        p["approx_mde_pp_at_pilot_completeness"],
    )
    assert (
        digest(proposed)
        == sizes["roster_checksum"]
        == read("manifest.json")["tasks"][task]["sha256"]
    )
    assert list(records(proposed)) == bank[:planned]
    for key, value in opportunities["sum"].items():
        assert value == sum(r[key] for r in opportunities["patterns"].values())
    for key in ("complete_only", "any_completion"):
        group = opportunities[key]
        same(rare_bound(group["events"], group["groups"]), group["magnitude_cap_pp"])
    timing = [float(row["total"]) for row in table("timing.csv") if row["task"] == task]
    assert len(timing) == N
    same(math.fsum(timing) / N, summary["seconds_per_item"])
    same(math.fsum(timing) * planned / (3600 * N), summary["projected_hours"])
    print(
        task,
        p["nonzero_complete"],
        "of",
        p["complete"],
        "complete grids can move.",
        planned,
        "fresh groups.",
    )


def verify_compute(x):
    """Reconstruct volumes and projections from the public per-batch counters."""
    batches = table("batches.csv")
    assert len(batches) == len(read("outputs.sha256.json"))
    key = {(r["role"], r["task"], r["rank"], r["repeat"]): r for r in batches}
    assert len(batches) == len(key)
    roles = ("qwen", *READERS, "pooled")
    planned = x["planned"]
    fields = (
        "requests",
        "repairs",
        "failed",
        "layout_only",
        "logical_input",
        "unique_input",
        "generated",
        "case_s",
    )
    for category, flag in (("all", "False"), ("repeats", "True")):
        group = [r for r in batches if r["repeat"] == flag]
        assert len(group) == len(roles) * len(TASKS) * (1 if flag == "True" else N)
        for field in fields:
            same(math.fsum(float(r[field]) for r in group), x[category][field])
    for r in table("timing.csv"):
        for role in roles:
            same(r[role], key[role, r["task"], r["rank"], "False"]["case_s"])
        same(r["total"], math.fsum(float(r[role]) for role in roles))
    later = []
    for task in TASKS:
        result = x["tasks"][task]
        groups = result["fresh"]
        primary = [r for r in batches if r["task"] == task and r["repeat"] == "False"]
        for field in fields:
            same(math.fsum(float(r[field]) for r in primary), result["measured"][field])
        assert result["fresh_calls"] == 22 * groups
        for k, (a, b) in {
            "calls_observed_rate": ("requests", "repairs"),
            "total_tokens_projected": ("logical_input", "generated"),
        }.items():
            same(sum(int(r[a]) + int(r[b]) for r in primary) * groups / N, result[k])
        subset = [r for r in table("timing.csv") if r["task"] == task and r["stage"] == "rest"]
        later.append(groups * math.fsum(float(r["total"]) for r in subset) / len(subset) / 3600)
    same(sum(later), planned["hours_using_later_cases_only"])
    for k in ("calls_observed_rate", "total_tokens_projected"):
        same(sum(v[k] for v in x["tasks"].values()), planned[k])
    runtime = math.fsum(float(r["load_s"]) + float(r["runner_s"]) for r in table("stages.csv"))
    same(runtime, x["runtime_s"])
    same(
        runtime * planned["hours_inference"] / (x["all"]["case_s"] + x["repeats"]["case_s"]),
        planned["hours_with_pilot_overhead"],
    )


def verify():
    if not __debug__:
        raise RuntimeError("Run without Python -O")
    check_files()
    for task in TASKS:
        verify_task(task)
    x = read("technical.json")
    assert sha(encode(read("outputs.sha256.json"))) == x["run_digest"]
    verify_compute(x)
    assert (
        sum(int(r["requests"]) + int(r["repairs"]) for r in table("batches.csv"))
        == x["total_measured_calls"]
    )
    assert sum(int(r["requests"]) for r in table("models.csv")) == x["all"]["requests"]
    for field in ("fresh", "fresh_calls"):
        assert sum(r[field] for r in x["tasks"].values()) == x["planned"][field]
    same(
        math.fsum(r["projected_hours"] for r in x["tasks"].values()),
        x["planned"]["hours_inference"],
    )
    print(
        "Verified",
        x["total_measured_calls"],
        "executions including repeats. Public aggregate checks passed.",
    )


def render(path):
    from figures import draw

    path.mkdir(parents=True, exist_ok=True)

    def typed(name, keys):
        return [{k: (v if k in keys else float(v)) for k, v in r.items()} for r in table(name)]

    tables = {
        "opportunity": read("opportunity.json"),
        "workflows": typed("workflows.csv", {"task", "policy"}),
    }
    rows = typed("feasibility.csv", {"task", "cap_binds"})
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float) and v.is_integer():
                r[k] = int(v)
    draw(path, read("technical.json"), tables, rows, read("manifest.json"))
    for name in ["pilot.pdf", *(f"pilot-{i}.png" for i in range(1, 5))]:
        print(
            name,
            "identical"
            if digest(path / name) == digest(PUBLIC / name)
            else "renderer bytes differ",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path)
    args = parser.parse_args()
    verify()
    if args.render:
        render(args.render)
