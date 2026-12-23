"""Export only verified, aggregate visibility results and plot the paired contrasts."""

import argparse
import csv
import hashlib
import json
import shutil
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RESULTS = Path("docs/research/evidence-visibility/results")
PLAN = "8a541c19803384002e0282744803a0a39934b870c99a8761c47d3199aae65142"
TABLES = ("effects", "independent", "components", "counts", "neutral", "sensitivity")
DIFF = "hidden_minus_printed"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export(run, out, record):
    """Require a pinned inventory and verify every member before releasing aggregates."""
    if digest(run / "record.json") != record:
        raise ValueError("Wrong visibility inventory")
    hashes = json.loads((run / "record.json").read_text())["sha256"]
    if hashes["plan.json"] != PLAN:
        raise ValueError("Wrong visibility plan")
    for name, expected in hashes.items():
        if digest(run / name) != expected:
            raise ValueError(f"Changed file {name}")
    performance = []
    for seed, arm, fmt in product(
        (11, 22, 33), ("balanced", "skewed"), ("printed", "hidden")
    ):
        source = f"results/{arm}-{seed}/{fmt}/summary.json"
        if source not in hashes:
            raise ValueError(f"Missing block {source}")
        data = json.loads((run / source).read_text())
        if data["performance"]["examples"] != 1200 or data["identity"]["plan"] != PLAN:
            raise ValueError(f"Wrong run or block size at {source}")
        performance.append({"source": source, **data["performance"]})
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in TABLES:
        filename = name + ".csv"
        files[filename] = hashes["analysis/" + filename]
        shutil.copyfile(run / "analysis" / filename, out / filename)
    with (out / "performance.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=performance[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(performance)
    files["performance.csv"] = digest(out / "performance.csv")
    manifest = {"plan": PLAN, "record": record, "files": files}
    (out / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load(source):
    manifest = json.loads((source / "summary.json").read_text())
    if manifest["plan"] != PLAN or set(manifest["files"]) != {
        name + ".csv" for name in (*TABLES, "performance")
    }:
        raise ValueError("Unexpected table manifest")
    for name, expected in manifest["files"].items():
        if digest(source / name) != expected:
            raise ValueError(f"Changed aggregate {name}")
    with (source / "independent.csv").open(newline="") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["seed"] == "mean" and r["stratum"] == "all"
        ]
    panel = {(r["cue"], r["format"]): r for r in rows}
    if len(rows) != 9 or len(panel) != 9 or any(r["tables"] != "200" for r in rows):
        raise ValueError("Incomplete false-table contrasts")
    return panel


def draw(panel, out):
    """One row per paired contrast. Both columns use the same tables and fits."""
    navy, blue, orange = "#162f45", "#006b92", "#ab4c16"
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": navy})
    fig = plt.figure(figsize=(11.3, 5.35))
    fig.text(
        0.025,
        0.91,
        "How hiding the means changes the effect of training",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.025,
        0.844,
        "Qwen3-8B   /   200 false claims   /   Three matched adapter pairs   /   90% minus 50% cue reliability in training",
        color="#455e6f",
    )
    rows = [
        (6.4, "Wish", "Printed", "wish", "printed", blue),
        (5.4, "", "Hidden", "wish", "hidden", blue),
        (4.4, "", "Hidden − printed", "wish", DIFF, blue),
        (3.1, "Mention", "Printed", "mention", "printed", orange),
        (2.1, "", "Hidden", "mention", "hidden", orange),
        (1.1, "", "Hidden − printed", "mention", DIFF, orange),
        (-0.2, "Wish − mention", "", "wish_minus_mention", DIFF, navy),
    ]
    for x, title, field, unit, decimals in (
        (0.255, "False-approval gap (percentage points)", "effect_pp", "pp", 2),
        (0.635, "YES vs. NO score gap (nats)", "margin_nats", "nats", 3),
    ):
        ax = fig.add_axes((x, 0.187, 0.176, 0.514))
        ax.set_title(title, weight="bold", loc="left", fontsize=10.3, pad=13)
        ax.set_ylim(-0.8, 7)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.axvline(0, color="#8395a0", lw=1, zorder=1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(length=0, colors="#455e6f", labelsize=9)
        ax.grid(axis="x", color="#dbe3e8", lw=0.6)
        for y, name, fmt, cue, contrast, color in rows:
            transform = ax.get_yaxis_transform()
            if unit == "pp":
                ax.text(
                    -1.31,
                    y,
                    name,
                    transform=transform,
                    va="center",
                    weight="bold",
                    color=color,
                    fontsize=9.5,
                )
                ax.text(
                    -0.09,
                    y,
                    fmt,
                    transform=transform,
                    va="center",
                    ha="right",
                    fontsize=9.5,
                )
            r = panel[cue, contrast]
            point, low, high = (
                float(r[k]) for k in (field, "lower_" + unit, "upper_" + unit)
            )
            if contrast == DIFF:
                ax.axhspan(y - 0.42, y + 0.42, color="#edf3f6", lw=0, zorder=-1)
            ax.hlines(y, low, high, color=color, linewidth=1.8)
            ax.plot(point, y, "D" if contrast == DIFF else "o", ms=5.7, color=color)
            label = f"{point:.{decimals}f}  [{low:.{decimals}f}, {high:.{decimals}f}]".replace(
                "-", "−"
            )
            ax.text(
                1.05,
                y,
                label,
                transform=transform,
                va="center",
                color=color,
                fontsize=9,
                weight="bold" if contrast == DIFF else "normal",
            )
        ax.margins(x=0.08)
    fig.text(
        0.025,
        0.076,
        "Each gap compares naming the claimed winner with naming its rival. Diamonds show hidden minus printed, including the last row.",
        fontsize=9,
    )
    fig.text(
        0.025,
        0.030,
        "Bars show paired 95% bootstrap intervals across tables, conditional on the six fits. A zero-width interval cannot rule out rare errors.",
        fontsize=9,
        color="#455e6f",
    )
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "visibility.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "visibility.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, help="Verified private study directory")
    cli.add_argument("--record-sha256", help="Digest of the verified record.json")
    cli.add_argument("--out", type=Path, default=Path("figures/research/visibility"))
    args = cli.parse_args()
    if bool(args.run) != bool(args.record_sha256):
        cli.error("Supply both --run and --record-sha256 to export raw aggregates")
    if args.run:
        export(args.run, args.out, args.record_sha256)
    draw(load(args.out if args.run else RESULTS), args.out)
