"""Export interpretable reader tables, with stable names for machine-readable supplements."""

import csv
from collections import defaultdict

from .evidence import TASK, WRITER, RATES, point
from .replication import display

PANEL_SUITES = ("five_task", "original_pair", "new_three")
ROUTE_SUITES = ("published", "old", "new")
OUTCOMES = ("correct", "wrong", "defer", "coverage", "conditional_accuracy")
WORK = (
    "requests",
    "calls",
    "retries",
    "recovery_calls",
    "input",
    "output",
    "cached",
    "cache_fraction",
    "tokens",
    "seconds",
    "latency",
    "usd",
)


def interval(label, v):
    d = {} if v is None else dict(zip((label, label + "_lo", label + "_hi"), v, strict=True))
    return d


def select(d, keys):
    return {k: d.get(k) for k in keys}


def flat(d, prefix=""):
    for k, v in d.items():
        key = prefix + str(k)
        if isinstance(v, dict):
            yield from flat(v, key + "/")
        else:
            yield key, v


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows in {path}")
    keys = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(keys), lineterminator="\n")
        w.writeheader()
        for r in rows:
            if any(isinstance(v, (list, dict, tuple)) for v in r.values()):
                raise ValueError("Expected one cell per measure")
            w.writerow({k: format(v, ".13g") if isinstance(v, float) else v for k, v in r.items()})


def record(table, ident, section, data):
    for k, v in flat(data):
        if v is None or isinstance(v, list) and len(v) == 3:
            table.append({**ident, "section": section, "metric": k, **interval("estimate", v)})


def panel_tables(e, t):
    p = e.raw["panel"]
    for c in (*TASK, *PANEL_SUITES):
        for w in WRITER:
            base = dict(task=c, writer=w)
            x = e.panel(c, w)
            current = e.x1(c, w)
            prec = x["precision"]["sample6"]
            counts = x.get("counts", {})
            support = counts.get("contrasts", {}).get("sample6", {})
            t["review_or_resample"].append(
                {
                    **base,
                    **interval("correct_difference_pp", current),
                    **interval("wrong_difference_pp", x["review_minus"]["sample6"]["wrong"]),
                    **interval("defer_difference_pp", x["review_minus"]["sample6"]["defer"]),
                    **interval("split_percent", x["rates"]["trigger"]),
                    **interval(
                        "conditional_on_split_pp", x["split_conditional"]["review_minus_sample"]
                    ),
                    **interval("vs_stop_pp", e.x1(c, w, ref="writer3")),
                    **interval("vs_unaided_panel_pp", e.x1(c, w, ref="fresh_panel")),
                    **select(
                        counts,
                        [
                            "sources",
                            "sources_any_split",
                            "valid_starts",
                            "split_starts",
                            "split_assignments",
                            "deferred_split_assignments",
                            "complete_grids",
                        ],
                    ),
                    **support,
                    **prec,
                }
            )
            for part in ("all20", "first3", "recovered", "first3_recovered"):
                view = e.panel(c, w, part)
                price = e.work(c, w, part)
                for policy, metrics in view["policies"].items():
                    vals = {o + "_pct": point(metrics.get(o)) for o in OUTCOMES}
                    t["decisions_and_work"].append(
                        {
                            **base,
                            "bank": part,
                            "policy": policy,
                            **vals,
                            **select(price["policies"][policy], WORK),
                        }
                    )
                for ref, value in view["review_minus"].items():
                    t["panel_differences"].append(
                        {
                            **base,
                            "bank": part,
                            "review_minus": ref,
                            **{
                                k: m
                                for o in OUTCOMES
                                for k, m in interval(o + "_pp", value.get(o)).items()
                            },
                        }
                    )
            for panel in ("panels", "panels_recovered"):
                for policy, block in e.panel(c, w, panel).items():
                    t["reader_replacements"].append(
                        {
                            **base,
                            "bank": panel,
                            "panel": policy,
                            **interval(
                                "vs_sample6_pp", block["review_minus"]["sample6"]["correct"]
                            ),
                            **interval("vs_stop_pp", block["review_minus"]["writer3"]["correct"]),
                            **interval("review_pct", block["policies"]["review"]["correct"]),
                            **select(
                                e.work(c, w, "panels")[policy][
                                    "all20" if panel == "panels" else "recovered"
                                ]["policies"]["review"],
                                WORK,
                            ),
                        }
                    )
            for part in ("all20", "first3", "recovered", "linked"):
                view = e.panel(c, w, part)
                for section in (
                    "rates",
                    "assignment",
                    "bounds",
                    "complement",
                    "complement_complete",
                    "transitions",
                    "split_conditional",
                ):
                    if section in view:
                        record(
                            t["panel_mechanisms"], dict(**base, bank=part), section, view[section]
                        )
                for section in ("complete", "fully_observed"):
                    if section in view:
                        for name in ("sample6", "always_review", "fresh_panel"):
                            record(
                                t["panel_mechanisms"],
                                dict(**base, bank=part),
                                section + "/" + name,
                                view[section]["review_minus"][name],
                            )
                if part == "linked":
                    record(
                        t["panel_mechanisms"],
                        dict(**base, bank=part),
                        "review_minus_sample6",
                        view["review_minus"]["sample6"],
                    )
            if c == "five_task" or c in TASK and c != "stints":
                for part, view in e.decomposition(c, w).items():
                    if isinstance(view, dict) and part != "undefined_replicates":
                        record(t["decision_decomposition"], base, part, view)
    for suite in p["suites"]:
        for writer in WRITER:
            t["leave_one_out"].append(
                dict(
                    study="panel",
                    task=suite,
                    writer=writer,
                    **interval("difference_pp", e.x1(suite, writer)),
                )
            )
    for name, view in e.raw["swaps"].items():
        if name in (
            "blind",
            "frozen",
            "recovered",
            "blind_recovered",
            "frozen_minus_blind",
            "recovered_minus_frozen",
            "blind_recovered_minus_blind",
            "recovered_minus_blind_recovered",
            "matched",
        ):
            record(t["controlled_edits"], {}, name, view)
        if name == "conditional":
            for action, d in view.items():
                for edit, item in d.items():
                    t["edited_correctness"].append(
                        {
                            "action": action,
                            "edit": edit,
                            "changed_groups": item["changes"],
                            **interval("correct_given_change", item["correct_given_change"]),
                            "defined_resamples": item["defined"],
                        }
                    )


def metric_row(values):
    return {k: v for k, v in values.items() if not isinstance(v, (list, dict))}


def routing_tables(e, t):
    for c in (*TASK, *ROUTE_SUITES):
        for w in ("qwen", "olmo"):
            base = dict(task=c, writer=w)
            r = e.route(c, w)
            for b in RATES:
                ident = {**base, "budget_percent_valid": int(b)}
                rates = r["absolute"][b]
                t["value_or_risk"].append(
                    {
                        **ident,
                        **interval("value_minus_risk_pp", e.v1(c, w, b)),
                        **interval("value_minus_stop_pp", r["gain_pp"][b]["value"]),
                        **interval("risk_minus_stop_pp", r["gain_pp"][b]["risk"]),
                        **interval(
                            "cost_matched_diff_pp", r["cost_matched_pp"][b]["value_minus_risk"]
                        ),
                        **{
                            k: point(row)
                            for k, row in rates.items()
                            if k.startswith(("risk_", "value_"))
                        },
                    }
                )
                for sec in ("gain_pp", "contrasts_pp", "cost_matched_pp", "absolute"):
                    record(t["budget_comparisons"], ident, sec, r[sec][b])
            for name, values in r["operating_10"].items():
                record(t["operating_10"], base, name, values)
            for sec in (
                "natural_pp",
                "actions_10_pp",
                "sensitivity_10_pp",
                "normalized_area_gain_pp",
                "calibration_intervals",
                "value_10_minus_baseline_pp",
            ):
                record(t["routing_sensitivities"], base, sec, r[sec])
            if c not in TASK:
                continue
            details = e.consensus(c, w)
            for rule in ("value", "risk"):
                key = rule + "_gain_pp"
                details.update(interval(key, details.pop(key)))
            t["consensus"].append({**base, **details})
            for name, values in r["curves"].items():
                for b, point_est in values.items():
                    t["all_routers"].append(
                        dict(
                            **base, rule=name, budget_percent_valid=int(b), **metric_row(point_est)
                        )
                    )
            for sec in (
                "never",
                "always",
                "disagreement",
                "rate_matched_random",
                "positive",
                "positive_capped_10",
            ):
                t["standalone"].append(
                    dict(**base, trigger=sec, action="review", **metric_row(r[sec]))
                )
            for sec in ("standalone", "on_disagreement", "on_all_valid"):
                for name, values in r[sec].items():
                    t["standalone"].append(
                        dict(**base, trigger=sec, action=name, **metric_row(values))
                    )
            for action, ranking in r["actions"].items():
                for head, curve in ranking.items():
                    for b, row in curve.items():
                        t["alternative_actions"].append(
                            dict(
                                **base,
                                rule=head,
                                action=action,
                                budget_percent_valid=int(b),
                                **metric_row(row),
                            )
                        )
            for name, vals in r["calibration"].items():
                if not isinstance(vals, dict):
                    continue
                t["calibration"].append(dict(**base, estimator=name, **metric_row(vals)))
                for first, last, n, pred, obs in vals.get("interval_bins", []):
                    t["reliability"].append(
                        dict(
                            **base,
                            estimator=name,
                            partition="width",
                            first=first,
                            last=last,
                            mass=n,
                            prediction=pred,
                            observed=obs,
                        )
                    )
                for j, (pred, obs) in enumerate(vals.get("deciles", [])):
                    if r["valid"] >= 100:
                        t["reliability"].append(
                            dict(
                                **base,
                                estimator=name,
                                partition="rank",
                                first=j,
                                last=j,
                                mass=r["valid"] / 10,
                                prediction=pred,
                                observed=obs,
                            )
                        )
            for group, vals in r["strata"].items():
                if not vals:
                    continue
                meta = dict(**base, group=group, n=vals["n"], errors=vals["errors"])
                t["writer_agreement"].append(
                    dict(**meta, quota="always", rule="all", **metric_row(vals["always"]))
                )
                for status in ("original_10", "fixed_10"):
                    for ranker, row in vals[status].items():
                        t["writer_agreement"].append(
                            dict(**meta, quota=status, rule=ranker, **metric_row(row))
                        )
            stats = r["targeting"]
            t["support"].append(
                dict(
                    **base,
                    n=r["inputs"],
                    valid=r["valid"],
                    **metric_row(stats),
                    **interval("linked_pp", r["linked_pp"]),
                    fill_low=stats["fill_limits"][0],
                    fill_high=stats["fill_limits"][1],
                )
            )
    ens = e.raw["routing"]
    for name, v in ens["primary_precision"]["leave_one_task_out_pp"].items():
        t["leave_one_out"].append(
            dict(
                study="ranking",
                task="without_" + name,
                writer="olmo",
                **interval("difference_pp", v),
            )
        )
    extra = e.raw["sensitivity"]
    for name, values in extra["by_task"].items():
        for w in ("qwen", "olmo"):
            for sec in ("all", "unanimous", "paired", "strata"):
                record(t["prompt_change"], dict(task=name, writer=w), sec, values[w][sec])
    for sec in ("all", "unanimous", "paired", "strata"):
        record(t["prompt_change"], dict(task="new", writer="olmo"), sec, extra["joint_olmo"][sec])


def export(e, out):
    from .technical import availability, all_calls

    tables = defaultdict(list)
    tables["grid_availability"].extend(availability(e.raw["technical"]))
    tables["acquisition"].extend(all_calls(e.raw["technical"]))
    panel_tables(e, tables)
    routing_tables(e, tables)
    for task, key, n, m, old, new in display(e):
        tables["replication"].append(
            dict(
                task=task,
                writer="qwen",
                comparison=key,
                earlier_n=n,
                first_three_n=m,
                **interval("earlier_pp", old),
                **interval("first_three_pp", new),
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    for name, records in tables.items():
        write_csv(out / f"{name}.csv", records)
    return {k: len(v) for k, v in tables.items()}
