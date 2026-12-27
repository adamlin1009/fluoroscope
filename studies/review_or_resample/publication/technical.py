"""Audit the public, label-free resource and availability summaries with no bank access."""

from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from .evidence import close, digest, load_file, X, V

STUDY = "c1e45c5a68ee0a9f2597385ecf7fafcac986d0451c98acf479276057ab35e32d"

SIZE = dict(tabfact=2000, boolq=2000, semtab=420, scitail=1227, ruletaker=2000, stints=2400)
QUARTER = dict(tabfact=500, boolq=500, semtab=105, scitail=307, ruletaker=500, stints=600)
WRITERS = ("qwen", "olmo")
PANEL = ("llama", "gemma", "mistral")


def plans(task, name, n, extra):
    part, model = name.split("_")
    if part == "probe":
        return {"perturbed": n}
    if model in WRITERS:
        return {"writer": 6 * n}
    reviews = extra if model == "phi" else n
    roles = {"blind": n, **{"review_" + w: 6 * reviews for w in WRITERS}}
    if model in PANEL and task == "stints":
        roles.update(fixed=2 * (n // 3), technical_repeat=n // 3)
    return roles


def require(ok, text):
    if not ok:
        raise ValueError(text)


def reconcile(data, size=SIZE, fraction=QUARTER):
    work = data["work"]
    expected = {"evaluation_" + m for m in (*PANEL, *WRITERS, "phi")} | {
        "probe_" + m for m in WRITERS
    }
    require(set(work) == expected, "Incomplete work registry")
    grand = Counter()
    by_model = {}
    warnings = []
    for name, worker in work.items():
        plan = {
            c + "/" + s: n for c in size for s, n in plans(c, name, size[c], fraction[c]).items()
        }
        detail = worker["by_task"]
        require(set(detail) == set(plan), "Missing strata for " + name)
        total = Counter()
        for k, n in sorted(plan.items()):
            v = Counter(detail[k])
            require(v["chains"] + v["skipped"] == n, "Planned opportunities " + name + "/" + k)
            require(
                v["calls"] == sum(v[a] for a in ("chains", "retry", "constrained", "step_two")),
                "Unaccounted request",
            )
            require(0 <= v["cached"] <= v["input"] and v["output"] >= 0, "Invalid token count")
            require(
                0 <= v["recovered_invalid"] <= v["original_invalid"] <= v["chains"],
                "Invalid repair counts",
            )
            if k.endswith(("blind", "writer", "perturbed")):
                require(v["skipped"] == 0, "Missing independent input")
            elif name != "evaluation_phi" and "/review_" in k:
                corpus, model = k.split("/review_")
                failures = work["evaluation_" + model]["by_task"][corpus + "/writer"][
                    "original_invalid"
                ]
                require(failures == v["skipped"], "Skipped count and writer failure count disagree")
            if k.startswith("stints/") and k.split("/")[1] in ("technical_repeat", "fixed"):
                mult = 2 if k.endswith("/fixed") else 1
                require(
                    v["skipped"] == mult * worker["checks"].get("anchor_missing", 0),
                    "Bad anchor count",
                )
            total.update(v)
        book = worker["book"]
        for field, entry in (
            ("chains", "first"),
            ("retry", "retry"),
            ("constrained", "forced0"),
            ("step_two", "forced1"),
        ):
            require(total[field] == book["attempts"].get(entry, 0), "Phase differs")
        for key in ("calls", "input", "output", "cached", "usd"):
            close(total[key], worker["totals"][key], key)
        close(total["usd"], sum(book["elapsed"].values()) * 0.00063248, "Wave pricing")
        repeat = worker["checks"].get("mismatches", 0)
        if repeat:
            warnings.append((name, repeat))
        by_model[name] = total
        grand.update(total)
    close(grand["usd"], data["totals"]["hot_usd"], "All jobs")
    require(grand["calls"] == data["totals"]["calls"], "Total dispatches")
    flags = []
    require(
        set(data["coverage"]) == {t + "/" + w for t in size for w in WRITERS}, "Incomplete coverage"
    )
    for key, row in sorted(data["coverage"].items()):
        n = size[key.split("/")[0]]
        v = Counter(row)
        require(
            n == v["n"]
            and v["valid_3"] == v["eligible"]
            and 0 <= v["valid_6"] <= v["valid_3"] <= n,
            "Eligibility differs",
        )
        for j in (3, 6):
            require(
                n - v[f"valid_{j}"]
                <= v[f"incomplete_recovered_{j}"]
                <= v[f"incomplete_reads_{j}"]
                <= n,
                "Impossible recovered coverage",
            )
            require(
                sum(v[f"unique_{j}_{i}"] for i in range(1, j + 1)) == v[f"valid_{j}"],
                "Unaccounted distinct texts",
            )
        if v["incomplete_reads_6"] * 100 > n:
            flags.append(key)
    require(flags == data["over_one_percent"], "Incomplete flag list")
    return by_model, grand, warnings


def lineage(forecast, bank, manifest, technical, predictor=V / "predictor"):
    """Check the links observable in the reviewer packet without access to Git."""
    release = manifest["join"]
    require(forecast["study"] == bank["study"] == release["study"] == STUDY, "Study mismatch")
    encoded = json.dumps(
        bank, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    require(sha256(encoded).hexdigest() == release["predictions"], "Joint bank mismatch")
    require((manifest["seed"], manifest["resamples"]) == (730109, 10_000), "Resampling mismatch")
    require(
        release["items"] == sum(SIZE.values()) and release["writer_inputs"] == 2 * release["items"],
        "Release size",
    )
    times = [
        datetime.fromisoformat(d) for d in (forecast["created"], bank["created"], release["opened"])
    ]
    require(all(t.tzinfo for t in times) and times[0] < times[1] < times[2], "Receipt order")
    require(forecast["slots"] == ["w0", "w1", "w2"], "Different starting slots")
    require(
        set(forecast["writer_receipts"]) == set(WRITERS) == set(forecast["predictions"]),
        "Writer roster",
    )
    for writer in WRITERS:
        rows = forecast["predictions"][writer]
        covered = sum(technical["coverage"][f"{c}/{writer}"]["eligible"] for c in SIZE)
        require(
            rows["records"] == release["items"]
            and rows["valid"] == covered
            and rows["reordered_exact"] is True,
            "Forecast coverage",
        )
        require(
            forecast["writer_receipts"][writer] == bank["trace"]["evaluation_" + writer]["files"],
            "Writer receipt",
        )
    require(
        set(forecast["frozen"])
        == {"projection.npz", "coefficients.json", "features.py", "runtime.py"},
        "Missing predictor",
    )
    for name, expected in forecast["frozen"].items():
        require(digest(predictor / name) == expected, "Changed predictor " + name)


def verify(folder: Path = X / "predictions"):
    tech = folder / "technical.json"
    seal = load_file(folder / "joint.json")
    require(
        digest(tech) == seal["technical"]
        and digest(folder / "forecasts.json") == seal["forecasts"],
        "Changed technical report",
    )
    data = load_file(tech)
    lineage(
        load_file(folder / "forecasts.json"),
        seal,
        load_file(folder.parent / "results/manifest.json"),
        data,
    )
    jobs, grand, warnings = reconcile(data)
    require(set(seal["trace"]) == set(jobs), "Job set differs")
    for k, job in seal["trace"].items():
        require(
            job["items"] == sum(SIZE.values()) and job["blocks"] == 80,
            "Wrong number of inputs or blocks",
        )
        require(sum(job["event_count"].values()) == jobs[k]["calls"], "Seal event count")
    require(grand["chains"] + grand["skipped"] == 579882, "Full plan does not reconcile")
    return jobs, grand, warnings


def main():
    result, total, warnings = verify()
    print(
        "Opportunity, token, work and receipt verification passed. Inspect all flagged cells separately."
    )
    print("Job / first / skipped / retries / natural failures / recovery failures / attempts")
    for key, values in sorted(result.items()):
        print(
            key,
            *[
                values[k]
                for k in (
                    "chains",
                    "skipped",
                    "retry",
                    "original_invalid",
                    "recovered_invalid",
                    "calls",
                )
            ],
        )
    print("Total", dict(total))
    print("Repeat mismatches requiring review", warnings)


def availability(data):
    """Disjoint stages in the attrition of a rectangular panel by writer and task."""
    for key, row in sorted(data["coverage"].items()):
        task, writer = key.split("/")
        c = Counter(row)
        yield dict(
            task=task,
            writer=writer,
            inputs=c["n"],
            eligible=c["eligible"],
            confidence_missing=c["confidence_missing"],
            **{
                f"{name}_{n}": value
                for n in (3, 6)
                for name, value in (
                    ("writer_incomplete", c["n"] - c[f"valid_{n}"]),
                    ("reader_only", c[f"incomplete_reads_{n}"] - c["n"] + c[f"valid_{n}"]),
                    ("complete", c["n"] - c[f"incomplete_reads_{n}"]),
                    ("rescued_grid", c[f"incomplete_reads_{n}"] - c[f"incomplete_recovered_{n}"]),
                    ("valid_single_text", c[f"unique_{n}_1"]),
                    ("valid_all_distinct", c[f"unique_{n}_{n}"]),
                )
            },
        )


def all_calls(data):
    for name, job in sorted(data["work"].items()):
        for role, r in sorted(job["by_task"].items()):
            phase, model = name.split("_")
            task, what = role.split("/", 1)
            fields = (
                "chains skipped first_unparsed layout retry original_invalid constrained "
                "step_two recovered_invalid calls input output cached seconds usd"
            ).split()
            yield dict(
                phase=phase,
                model=model,
                task=task,
                role=what,
                **{field: r.get(field, 0) for field in fields},
            )


if __name__ == "__main__":
    main()
