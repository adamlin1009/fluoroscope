"""Reproduce the assignment figure and export only completed aggregate results."""

import argparse
import csv
import json
import shutil
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from report_visibility import digest

PLAN = "413089b4206e54596f203c44d0dada323659eef32d8b67d12a0f63114611ea81"
RESULTS = Path("docs/research/assignment/results")
TABLES = ("counts", "descriptives", "effects", "independent")
PAIRS = ("original", "5101", "5102")
DISPLAY = [*PAIRS, "alternates", "contrast"]
LABELS = ["Original", "5101", "5102", "Alternate mean", "Alternate − original"]
CUES = {"favor": "Favored", "oppose": "Opposed", "gap": "Favored − opposed"}


def export(root, out, record):
    if digest(root / "record.json") != record:
        raise ValueError("Assignment inventory mismatch")
    hashes = json.loads((root / "record.json").read_text())["sha256"]
    if hashes["plan.json"] != PLAN:
        raise ValueError("Wrong assignment run")
    for name, sha in hashes.items():
        if digest(root / name) != sha:
            raise ValueError(f"Changed study file {name}")
    timings = []
    for pair, arm, seed, fmt in product(
        PAIRS, ("balanced", "skewed"), (22, 33), ("printed", "hidden")
    ):
        key = f"{pair}-{arm}-{seed}"
        name = f"results/{key}/{fmt}/summary.json"
        if name not in hashes:
            raise ValueError(f"Missing block {name}")
        block = json.loads((root / name).read_text())
        meta = block["identity"]
        if (
            meta["plan"],
            meta["adapter"],
            meta["format"],
            block["performance"]["examples"],
        ) != (PLAN, key, fmt, 1200):
            raise ValueError("Changed block")
        timings.append({"source": name, **block["performance"]})
    files = {}
    out.mkdir(exist_ok=True, parents=True)
    for label in TABLES:
        name = f"{label}.csv"
        files[name] = hashes["analysis/" + name]
        shutil.copyfile(root / "analysis" / name, out / name)
    with (out / "performance.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=timings[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(timings)
    files["performance.csv"] = digest(out / "performance.csv")
    manifest = {"record": record, "plan": PLAN, "files": files}
    (out / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load(source):
    manifest = json.loads((source / "summary.json").read_text())
    if manifest["plan"] != PLAN or set(manifest["files"]) != {
        f"{k}.csv" for k in (*TABLES, "performance")
    }:
        raise ValueError("Wrong aggregate manifest")
    for name, sha in manifest["files"].items():
        if digest(source / name) != sha:
            raise ValueError(f"Changed report table {name}")
    with (source / "independent.csv").open(newline="") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["format"] == "hidden" and r["seed"] == "mean" and r["cue"] in CUES
        ]
    panel = {
        (r["truth"], r["cue"], r["pair"]): tuple(
            float(r[k]) for k in ("effect_pp", "lower_pp", "upper_pp")
        )
        for r in rows
    }
    if len(rows) != len(panel) or set(panel) != set(
        product(("NO", "YES"), CUES, DISPLAY)
    ):
        raise ValueError("Incomplete or duplicate estimates")
    return panel


def draw(panel, out):
    navy, blue, rust = "#153047", "#006d92", "#a34c19"
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 10, "text.color": navy}):
        fig = plt.figure(figsize=(11.8, 6.8))
        fig.text(
            0.025,
            0.929,
            "How training changed approval rates with the means hidden",
            fontsize=16,
            weight="bold",
        )
        fig.text(
            0.025,
            0.876,
            "Qwen3-8B    /    400 fresh tables    /    Training cue reliability of 90% minus 50%    /    Percentage points",
            color="#425f72",
        )
        lo = min(0, *(v[1] for v in panel.values()))
        hi = max(0, *(v[2] for v in panel.values()))
        pad = max(1, (hi - lo) * 0.07)
        for truth, heading, base, color in [
            ("NO", "False claims   /   YES is an error", 0.55, rust),
            ("YES", "True claims   /   YES is correct", 0.165, blue),
        ]:
            fig.text(
                0.025, base + 0.26, heading, weight="bold", fontsize=11, color=color
            )
            for col, (cue, label) in enumerate(CUES.items()):
                ax = fig.add_axes([0.185 + 0.273 * col, base, 0.205, 0.221])
                ax.set_title(label, weight="bold", fontsize=10.5, pad=6)
                ax.set_xlim(lo - pad, hi + pad)
                ax.set_ylim(-0.55, 4.55)
                ax.spines[:].set_visible(False)
                ax.grid(axis="x", lw=0.6, color="#dce5ea")
                ax.axvline(0, lw=1.0, color="#8395a0")
                ax.axhspan(-0.43, 0.43, lw=0, color="#eaf1f5", zorder=-1)
                ax.tick_params(length=0, pad=5, labelsize=9, labelcolor="#415a6b")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.set_yticks(range(4, -1, -1), LABELS if col == 0 else [""] * 5)
                for y, pair in enumerate(reversed(DISPLAY)):
                    point, low, high = panel[truth, cue, pair]
                    ink = navy if y == 0 else color
                    ax.hlines(y, low, high, color=ink, lw=1.9, zorder=2)
                    ax.plot(point, y, "D" if y == 0 else "o", color=ink, ms=5.4)
                    txt = (f"{point:+.2f}" if point else "0.00").replace("-", "−")
                    ax.text(
                        1.03,
                        y,
                        txt,
                        transform=ax.get_yaxis_transform(),
                        va="center",
                        fontsize=9,
                        color=ink,
                        weight="bold" if y == 0 else "normal",
                    )
        fig.text(
            0.025,
            0.069,
            "Each row averages seeds 22 and 33. The alternate mean gives 5101 and 5102 equal weight. Diamonds subtract the original assignment.",
            fontsize=9,
        )
        fig.text(
            0.025,
            0.031,
            "Bars show paired 95% intervals across tables conditional on the fitted adapters. The first diamond in the top row of panels is primary.",
            fontsize=9,
            color="#425f72",
        )
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "assignment.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "assignment.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--record-sha256")
    cli.add_argument("--out", type=Path, default=Path("figures/research/assignment"))
    args = cli.parse_args()
    if bool(args.run) != bool(args.record_sha256):
        cli.error("Pass --run and --record-sha256 together")
    if args.run:
        export(args.run, args.out, args.record_sha256)
    draw(load(args.out if args.run else RESULTS), args.out)
