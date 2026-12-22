"""Verify and plot the completed printed-means comparison. No model access."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt

RESULTS = Path("docs/research/comparison/results")
RECORD = "317daaa2a9ac61cbc4f285ecbfb736a84159689815aa9d2f12d05b6abf53c06e"
TABLES = (
    "test/independent.csv",
    "test/effects.csv",
    "test/metrics.csv",
    "dev/probes.csv",
    "dev/diffs.csv",
    "dev/effects.csv",
    "dev/metrics.csv",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(run, dest):
    """Reaudit the final result before extracting summaries from the private run."""
    record = run / "record.json"
    if digest(record) != RECORD:
        raise ValueError("Unexpected original study inventory")
    sources = json.loads(record.read_text())["sha256"]
    with TemporaryDirectory() as folder:
        check = Path(folder) / "audit.csv"
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "scripts/audit_comparison.py",
                str(run),
                "--out",
                str(check),
            ],
            check=True,
        )
        if digest(check) != sources["analysis/test/independent.csv"]:
            raise ValueError("Independent estimates changed")

    hashes = {}
    for key in TABLES:
        source = run / "analysis" / key
        if digest(source) != sources["analysis/" + key]:
            raise ValueError(f"Changed study file {key}")
        hashes[key] = digest(source)
        (dest / key).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, dest / key)

    rows = []
    for key, expected in sorted(sources.items()):
        if key.endswith(("/training.json", "/summary.json")):
            path = run / key
            if digest(path) != expected:
                raise ValueError(f"Changed timing source {key}")
            rows.append({"source": key, **json.loads(path.read_text())["performance"]})
    if len(rows) != 82:
        raise ValueError("Expected six fits and 76 scoring blocks")
    with (dest / "performance.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    hashes["performance.csv"] = digest(dest / "performance.csv")
    (dest / "summary.json").write_text(
        json.dumps({"record": RECORD, "files": hashes}, indent=2) + "\n"
    )


def load(folder):
    manifest = json.loads((folder / "summary.json").read_text())
    if manifest["record"] != RECORD or set(manifest["files"]) != {
        *TABLES,
        "performance.csv",
    }:
        raise ValueError("Invalid comparison summary")
    for key, expected in manifest["files"].items():
        if digest(folder / key) != expected:
            raise ValueError(f"Mismatch for {key}")
    with (folder / "test/independent.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [r["seed"] for r in rows] != ["11", "22", "33", "mean"]:
        raise ValueError("Unexpected seed rows")
    return rows


def draw(rows, out):
    """Display the two score components beside their paired contrast."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 10,
            "text.color": "#172e41",
            "axes.labelcolor": "#344d60",
            "xtick.color": "#455d6d",
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.65), sharey=True)
    fig.subplots_adjust(left=0.112, right=0.95, top=0.70, bottom=0.24, wspace=0.25)
    blue, orange, dark = "#006B9B", "#B44912", "#132F48"
    fig.text(
        0.027,
        0.91,
        "How training changed support for false claims",
        size=16,
        weight="bold",
    )
    mean = rows[-1]
    errors = sum(
        int(mean[f"{arm}_{cue}_yes"])
        for arm in ("balanced", "skewed")
        for cue in ("favor", "oppose")
    )
    fig.text(
        0.027,
        0.836,
        f"Final author prompt   /   {mean['n_false']} held-out tables with printed means   /   "
        f"{errors:,} false approvals in {4 * int(mean['n_per_component']):,} cued decisions",
        color="#445967",
    )
    for ax in (left, right):
        ax.set_ylim(-0.52, 3.52)
        ax.axhspan(-0.45, 0.45, color="#eef3f6", lw=0, zorder=-2)
        ax.axvline(0, color="#768996", lw=1, zorder=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.grid(axis="x", alpha=0.3, lw=0.6)
    left.set_yticks([3, 2, 1, 0], ["Seed 11", "Seed 22", "Seed 33", "Mean"])
    left.set_xlim(-5.5, 0.38)
    left.set_xticks(range(-5, 1))
    left.set_title(
        "A    Change in YES vs. NO score (nats)",
        loc="left",
        fontsize=11,
        weight="bold",
        pad=12,
    )
    right.set_title(
        "B    Favored minus opposed", loc="left", fontsize=11, weight="bold", pad=12
    )
    right.set_xlim(-0.08, 1.65)
    right.set_xticks([0, 0.3, 0.6, 0.9, 1.2, 1.5])
    for y, r in zip([3, 2, 1, 0], rows, strict=True):
        f, o = float(r["favor_nats"]), float(r["oppose_nats"])
        left.plot([o, f], [y, y], color="#9eabb3", lw=1.7, zorder=1)
        for x, color, marker, dx, align, name in [
            (o, orange, "s", -7, "right", "Opposed"),
            (f, blue, "o", 7, "left", "Favored"),
        ]:
            left.plot(
                x,
                y,
                marker=marker,
                ms=6,
                linestyle="none",
                color=color,
                label=name if y == 3 else None,
            )
            left.annotate(
                f"{x:.3f}".replace("-", "−"),
                (x, y),
                xytext=(dx, 0),
                textcoords="offset points",
                ha=align,
                va="center",
                bbox={
                    "facecolor": "#eef3f6" if y == 0 else "white",
                    "edgecolor": "none",
                    "pad": 0.8,
                },
                color=color,
                fontsize=9,
            )
        d, lo, hi = (
            float(r[key])
            for key in ("margin_change_nats", "margin_lower_nats", "margin_upper_nats")
        )
        right.errorbar(
            d,
            y,
            xerr=[[d - lo], [hi - d]],
            fmt="D" if y == 0 else "o",
            color=dark if y == 0 else blue,
            capsize=3,
            lw=1.6,
            markersize=6,
        )
        right.annotate(
            f"{d:+.3f}",
            (hi, y),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            weight="bold" if y == 0 else "normal",
        )
    left.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        handlelength=1,
    )
    right.set_xlabel("Change in gap (nats)", labelpad=9)
    fig.text(
        0.027,
        0.032,
        "Changes compare 90% with 50% cue reliability in training. Bars in B show 95% paired table intervals for these fits.",
        fontsize=9,
        color="#445967",
    )
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "score_changes.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "score_changes.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        help="Recreate compact outputs from the completed original study",
    )
    parser.add_argument("--out", type=Path, default=Path("figures/research/comparison"))
    args = parser.parse_args()
    source = RESULTS
    if args.run:
        source = args.out
        export(args.run, source)
    draw(load(source), args.out)
