"""Render any combination of probe metrics, checkpoint diffs, evals and scans."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def configure_pub_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    plt.rcParams.update(
        {
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(fig, out_dir, name):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    try:
        for ext in ("pdf", "png"):
            fig.savefig(Path(out_dir) / f"{name}.{ext}")
    finally:
        plt.close(fig)


def _layer_curve(df, metric, label, out_dir, name, chance=None):
    configure_pub_style()
    df = df.sort_values("layer")
    x, mean, sd = df["layer"], df[f"{metric}_mean"], df[f"{metric}_std"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(x, mean, color="#0072B2", marker=".", label="Mean ± 1 SD")
    lower = 0 if chance is not None else -1
    ax.fill_between(
        x,
        (mean - sd).clip(lower, 1),
        (mean + sd).clip(lower, 1),
        color="#0072B2",
        alpha=0.2,
    )
    if chance is not None:
        ax.axhline(chance, ls="--", color="gray", label=f"Chance ({chance:.2f})")
        ax.set_ylim(0, 1.02)
    else:
        ax.set_ylim(max(-1, (mean - sd).min() - 0.05), 1.02)
    ax.set(xlabel="Transformer layer", ylabel=label)
    if "synthetic" in df and df["synthetic"].any():
        ax.set_title("Synthetic scores for plot verification")
    ax.legend(frameon=False)
    save_figure(fig, out_dir, name)


def plot_layer_probe_curve(probe_csv: str, out_dir: str = "figures") -> None:
    """Plot AUROC and, when present, true positive rate at 1% false positives."""
    df = pd.read_csv(probe_csv)
    _layer_curve(df, "auroc", "Probe AUROC", out_dir, "probe_auroc_by_layer", 0.5)
    if "tpr_at_1pct_fpr_mean" in df:
        _layer_curve(
            df,
            "tpr_at_1pct_fpr",
            "TPR at 1% FPR",
            out_dir,
            "probe_tpr_at_1pct_fpr_by_layer",
            0.01,
        )


def plot_model_diff(diff_csv: str, out_dir: str = "figures") -> None:
    _layer_curve(
        pd.read_csv(diff_csv),
        "cosine_sim",
        "Residual cosine similarity",
        out_dir,
        "cosine_similarity_by_layer",
    )


def _rates(df, group, label, out_dir, name):
    """Wilson intervals stay informative even for zero hits or all successes."""
    df = df.dropna(subset=[group, "score"])
    if df.empty:
        raise ValueError(f"No valid samples for {label}")
    configure_pub_style()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    groups = df.groupby(group, sort=True)
    models = sorted(df["model"].unique())
    width = 0.8 / len(groups)
    colors = sns.color_palette("colorblind", len(groups))
    for i, (key, rows) in enumerate(groups):
        stats = rows.groupby("model")["score"].agg(["mean", "count"])
        p, n, z = stats["mean"], stats["count"], 1.96
        center = (n * p + z**2 / 2) / (n + z**2)
        radius = z * (n * p * (1 - p) + z**2 / 4) ** 0.5 / (n + z**2)
        x = [models.index(m) - 0.4 + (i + 0.5) * width for m in stats.index]
        ax.errorbar(x, center, yerr=radius, fmt="none", color=colors[i], capsize=4)
        ax.scatter(x, p, label=key, color=colors[i], zorder=3)
    ax.set_xticks(range(len(models)), models, rotation=15 if len(models) > 1 else 0)
    ax.set(
        ylabel=f"{label} (95% CI)", ylim=(-0.05, 1.05), xlim=(-0.5, len(models) - 0.5)
    )
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    save_figure(fig, out_dir, name)


def plot_inspect_eval_by_framing(
    log_dir: str = "logs", out_dir: str = "figures"
) -> None:
    """Plot task grades by framing or thinking mode and link to the transcripts."""
    from inspect_ai.analysis import (
        EvalModel,
        evals_df,
        log_viewer,
        prepare,
        samples_df,
        score_to_float,
    )
    from inspect_viz import Data
    from inspect_viz.mark import cell
    from inspect_viz.plot import plot, write_html

    models = evals_df(log_dir, columns=EvalModel, quiet=True)[["log", "model"]]
    df = samples_df(log_dir, quiet=True).merge(models, on="log", validate="m:1")
    # The online keyword scorer is a count, not the task grade.
    grades = df.filter(
        regex="^score_(model_graded_qa|includes|match)$"
    ).columns.tolist()
    if not grades:
        raise ValueError("No task grades in Inspect logs")
    # A replay targets one .eval file, even if other logs share its directory.
    viewer_dir = str(Path(log_dir).parent) if Path(log_dir).is_file() else str(log_dir)
    df = prepare(
        df,
        [
            score_to_float(grades),
            log_viewer("sample", {viewer_dir: "http://localhost:7575/"}),
        ],
    )
    df["score"] = df[grades].bfill(axis=1).iloc[:, 0]
    df = df.dropna(subset=["score"])
    if df.empty:
        raise ValueError("No scored Inspect samples")
    if "metadata_framing" in df and df["metadata_framing"].notna().any():
        _rates(
            df, "metadata_framing", "Task success", out_dir, "eval_framing_comparison"
        )
    if "metadata_thinking" in df and df["metadata_thinking"].notna().any():
        modes = df.dropna(subset=["metadata_thinking"]).copy()
        modes["thinking"] = modes["metadata_thinking"].map(
            {False: "Thinking off", True: "Thinking on"}
        )
        _rates(modes, "thinking", "Task success", out_dir, "eval_thinking_comparison")

    if df.duplicated(["model", "id"]).any():
        df["model"] = (
            df["model"]
            + " · "
            + df["eval_id"].str[:6]
            + " · "
            + df["epoch"].astype(str)
        )
    data = Data(df[["id", "model", "score", "log_viewer"]])
    chart = plot(
        cell(
            data,
            x="id",
            y="model",
            fill="score",
            tip=True,
            inset=1,
            href="log_viewer",
            target="_blank",
        ),
        title="Task scores · Click a sample to open its transcript",
        color_domain=[0, 1],
        color_scheme="blues",
        legend="color",
        margin_left=230,
        margin_bottom=110,
        x_tick_rotate=45,
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    write_html(Path(out_dir) / "eval_samples.html", chart)


def plot_scout_flags(scans: str = "scans", out_dir: str = "figures") -> None:
    """Plot positive-result fractions from the most recent completed scan."""
    from inspect_scout import scan_list, scan_results_df

    complete = [s for s in scan_list(str(scans)) if s.complete]
    if not complete:
        raise ValueError(f"No completed scans in {scans}")
    latest = max(complete, key=lambda s: s.spec.timestamp)
    frames = []
    for name, rows in scan_results_df(latest.location).scanners.items():
        rows = rows.dropna(subset=["value"])
        frames.append(
            pd.DataFrame(
                {
                    "scanner": name,
                    "model": rows["transcript_model"],
                    "score": rows["value"] > 0,
                }
            )
        )
    _rates(pd.concat(frames), "scanner", "Flagged transcripts", out_dir, "scout_flags")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-csv")
    parser.add_argument("--diff-csv")
    parser.add_argument("--log-dir")
    parser.add_argument("--scans", help="Parent directory of Scout scans")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()
    if not any([args.probe_csv, args.diff_csv, args.log_dir, args.scans]):
        parser.error("provide at least one input")
    if args.probe_csv:
        plot_layer_probe_curve(args.probe_csv, args.out_dir)
    if args.diff_csv:
        plot_model_diff(args.diff_csv, args.out_dir)
    if args.log_dir:
        plot_inspect_eval_by_framing(args.log_dir, args.out_dir)
    if args.scans:
        plot_scout_flags(args.scans, args.out_dir)


if __name__ == "__main__":
    main()
