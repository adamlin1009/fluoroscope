"""Long-form CSV exports. Probabilities stored here are unrounded proportions unless marked pp."""

from pathlib import Path
import csv

from printkit import TASKS
from graphics import NAMES


def write(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def comparisons(data):
    for t, x in data.items():
        for arm, stats in x["operational"]["comparisons"].items():
            for k, v in stats.items():
                if isinstance(v, dict):
                    yield dict(
                        task=t,
                        contrast="adaptive_minus_" + arm,
                        metric=k,
                        more_expensive="adaptive"
                        if stats["more_expensive"] == "adaptive"
                        else arm
                        if stats["more_expensive"] == "comparator"
                        else "tie",
                        **v,
                    )


def original(data):
    for t, r in data.items():
        tr = r["reference"]
        all_pairs = dict(tr)
        for label, z in zip(
            ("llama", "gemma", "mistral"), tr["distinct_minus_blind_singles"], strict=True
        ):
            all_pairs[f"distinct_minus_unaided_{label}_blind_matched"] = z
        for k, stat in all_pairs.items():
            if isinstance(stat, dict) and "paired_percentiles_pp" in stat:
                yield dict(
                    task=t,
                    contrast=k,
                    n=stat["n"],
                    effect_pp=stat["gain_pp"],
                    lower_pp=stat["paired_percentiles_pp"][0],
                    upper_pp=stat["paired_percentiles_pp"][1],
                    helped=stat["helped"],
                    hurt=stat["hurt"],
                    unchanged=stat["unchanged"],
                )


def workflows(data):
    for t in TASKS:
        for arm, stats in data[t]["operational"]["totals"].items():
            for key, z in stats.items():
                yield dict(task=t, policy=arm, metric=key, **z)


def per_thousand(data):
    for t in TASKS:
        stats = data[t]["operational"]
        for arm in NAMES:
            x = stats["totals"][arm]

            def point(k, x=x):
                return x[k]["mean"]

            yield dict(
                task=t,
                policy=arm,
                n=stats["n"],
                correct=1000 * point("correct"),
                incorrect=1000 * point("incorrect"),
                deferred=1000 * point("defer"),
                accuracy_given_coverage=point("conditional"),
                nominal=point("nominal"),
                calls=point("calls"),
                retries=point("retries"),
                input=point("input"),
                output=point("generated"),
                seconds=point("seconds"),
                on_call_frontier=arm in stats["frontier"]["calls"],
                on_token_frontier=arm in stats["frontier"]["tokens"],
            )


def groups(data):
    for t, x in data.items():
        for group, z in x["operational"]["strata"].items():
            for var, v in z.items():
                if var not in ("n", "frequency"):
                    for scope, ci in v.items():
                        yield dict(
                            task=t, stratum=group, n=z["n"], denominator=scope, metric=var, **ci
                        )


def drivers(data):
    for t, x in data.items():
        for kind, m in [
            ("natural", x["natural"]["mechanism"]),
            ("controlled_p25", x["advice"]["drivers"]),
        ]:
            for k, g in m["groups"].items():
                yield dict(task=t, condition=kind, category=k, denominator=m["n"], **g)


def stress(data):
    for t, x in data.items():
        for z in x["advice"]["curve"]:
            row = z["complete_gain"]
            yield dict(
                task=t,
                recommendation_error=z["p"],
                matched_n=row["n"],
                shared=z["shared"]["complete_accuracy"],
                independent=z["independent"]["complete_accuracy"],
                gain_pp=row["gain_pp"],
                lower_pp=row["paired_percentiles_pp"][0],
                upper_pp=row["paired_percentiles_pp"][1],
                all_input_correct_difference=z["operational_gain"]["mean"],
                all_input_low=z["operational_gain"]["low"],
                all_input_high=z["operational_gain"]["high"],
                shared_minus_blind_pp=z["shared"]["minus_blind"]["gain_pp"],
                independent_minus_blind_pp=z["independent"]["minus_blind"]["gain_pp"],
                blind_matched_n=z["shared"]["minus_blind"]["n"],
            )


def missed(data):
    for t, x in data.items():
        op = x["operational"]
        for name, pair in x["matched"].items():
            full = op["comparisons"][name]["correct"]
            link = x["linked_adaptive"]["comparisons"][name]["correct"]
            limits = op["width_from_unanswered"][name]
            gap = pair["effect"]
            yield dict(
                task=t,
                contrast="adaptive_minus_" + name,
                n=x["n"],
                all_pp=100 * full["mean"],
                all_low_pp=100 * full["low"],
                all_high_pp=100 * full["high"],
                matched_n=pair["n"],
                matched_pp=gap["gain_pp"],
                matched_low_pp=gap["paired_percentiles_pp"][0],
                matched_high_pp=gap["paired_percentiles_pp"][1],
                linked_components=x["linked_adaptive"]["components"],
                linked_low_pp=100 * link["low"],
                linked_high_pp=100 * link["high"],
                missing_min_pp=100 * limits[0],
                missing_max_pp=100 * limits[1],
            )


def moves(data):
    for t, x in data.items():
        n = x["natural"]
        for key, stats in n["review_and_movement"].items():
            group, motion = key.split("/")
            gap = stats["review_minus_writer"]
            yield dict(
                task=t,
                writer=group,
                movement=motion,
                n=gap["n"],
                rescued_expected_count=stats["gains"],
                spoiled_expected_count=stats["harms"],
                gain_pp=gap["gain_pp"],
                low_pp=gap["paired_percentiles_pp"][0],
                high_pp=gap["paired_percentiles_pp"][1],
            )


def diversity(data):
    for t, x in data.items():
        for category, z in x["natural"]["by_category"].items():
            yield dict(
                task=t,
                category=category,
                all_groups=x["categories"][category],
                complete=z["n"],
                at_least_two=z["at_least_two"],
                shift=z["sensitive"],
                llama=z["varying_by_reader"][0],
                gemma=z["varying_by_reader"][1],
                mistral=z["varying_by_reader"][2],
                distribution_minus_shared_pp=z["contrast"]["gain_pp"],
                review_minus_writers_pp=z["review_minus_writer"]["gain_pp"],
            )


def changes(data):
    for t, x in data.items():
        a = x["advice"]
        for key, g in a["by_direction"].items():
            stat = g["matched"]
            ci = stat["paired_percentiles_pp"] or [None, None]
            yield dict(
                task=t,
                type=key,
                complete=a["complete"],
                n=stat["n"],
                conditional_gain_pp=stat["gain_pp"],
                low_pp=ci[0],
                high_pp=ci[1],
                contribution_pp=g["contribution_pp"],
            )


def emit(dest: Path, data):
    dest.mkdir(parents=True, exist_ok=True)
    for name, source in [
        ("policies", per_thousand),
        ("all_metrics", workflows),
        ("adaptive", comparisons),
        ("original", original),
        ("strata", groups),
        ("controlled", stress),
        ("mechanism", drivers),
        ("sensitivity", missed),
        ("review_value", moves),
        ("categories", diversity),
        ("advice_types", changes),
    ]:
        write(dest / (name + ".csv"), source(data))
