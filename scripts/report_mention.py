"""Export audited, paired mention estimates and draw the two outcome scales."""

import argparse
import csv
import json
import math
import shutil
from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from replay_mention import verify
from report_visibility import digest

PLAN = "6ebd5cdc5525bcb910b783645d21628af3e18961d799130be3a120cc3e737315"
OUT = Path("docs/research/mention/results")
OLD = Path("docs/research/assignment/results/effects.csv")
OLD_HASH = "adf36293d0b64b452487f28a0d173cb1638489e3be3be72dced12ef18257866a"
GROUPS = {"original": "Original", "5101": "5101", "5102": "5102", "mean": "Mean"}
CUES = {"wish": "Wish", "mention": "Mention", "wish_minus_mention": "Wish − mention"}
FILES = ("effects", "independent", "counts", "repeat", "tables")
METRICS = (
    ("margin_nats", "lower_nats", "upper_nats"),
    ("effect_pp", "lower_pp", "upper_pp"),
)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sensitivity(old, effects):
    """Replace the new wish estimate by its assignment-v1 counterpart."""
    prior = [
        r
        for r in old
        if (r["seed"], r["format"], r["truth"], r["cue"])
        == ("mean", "hidden", "NO", "gap")
        and r["pair"] in ("original", "5101", "5102")
    ]
    if len(prior) != 3 or len({r["pair"] for r in prior}) != 3:
        raise ValueError("Missing historical wish estimate")
    rows = [r for r in effects if r["pair"] == r["seed"] == "mean" and r["cue"] in CUES]
    if len(rows) != 3 or {r["cue"] for r in rows} != set(CUES):
        raise ValueError("Missing paired estimate")
    result = {}
    for metric, _, _ in METRICS:
        current = {r["cue"]: float(r[metric]) for r in rows}
        earlier = mean(float(r[metric]) for r in prior)
        contrast = earlier - current["mention"]
        if not math.isclose(
            current["wish"] - current["mention"],
            current["wish_minus_mention"],
            abs_tol=1e-10,
        ):
            raise ValueError("Wrong component arithmetic")
        result[metric] = {
            "archived_wish": earlier,
            "archived_wish_minus_mention": contrast,
            "matched_wish_minus_mention": current["wish_minus_mention"],
        }
    return result


def export(root, out, record):
    if digest(root / "record.json") != record:
        raise ValueError("Wrong mention inventory")
    hashes = json.loads((root / "record.json").read_text())["sha256"]
    if hashes["plan.json"] != PLAN or digest(OLD) != OLD_HASH:
        raise ValueError("Wrong mention plan or historical estimates")
    for path, expected in hashes.items():
        if digest(root / path) != expected:
            raise ValueError(f"Changed file {path}")
    timings = []
    for pair, arm, seed in product(
        ("original", "5101", "5102"), ("balanced", "skewed"), (22, 33)
    ):
        name = f"{pair}-{arm}-{seed}"
        path = f"results/{name}/hidden/summary.json"
        if path not in hashes:
            raise ValueError(f"Unrecorded timing {name}")
        data = json.loads((root / path).read_text())
        key = data["identity"]
        if (
            key["plan"],
            key["adapter"],
            key["format"],
            data["performance"]["examples"],
        ) != (PLAN, name, "hidden", 800):
            raise ValueError("Wrong scoring block")
        timings.append({"adapter": name, **data["performance"]})
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for stem in FILES:
        name = stem + ".csv"
        files[name] = hashes["analysis/" + name]
        shutil.copyfile(root / "analysis" / name, out / name)
    with (out / "performance.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=timings[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(timings)
    files["performance.csv"] = digest(out / "performance.csv")
    check = sensitivity(read(OLD), read(out / "independent.csv"))
    summary = {"record": record, "plan": PLAN, "files": files, "batch_check": check}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def load(source):
    info = json.loads((source / "summary.json").read_text())
    if info["plan"] != PLAN or set(info["files"]) != {
        s + ".csv" for s in (*FILES, "performance")
    }:
        raise ValueError("Wrong aggregate files")
    for name, expected in info["files"].items():
        if digest(source / name) != expected:
            raise ValueError(f"Changed {name}")
    verify(source / "tables.csv", source / "effects.csv")
    rows = read(source / "independent.csv")
    if digest(OLD) != OLD_HASH or info["batch_check"] != sensitivity(read(OLD), rows):
        raise ValueError("Changed batching check")
    selected = [r for r in rows if r["seed"] == "mean" and r["cue"] in CUES]
    panel = {(r["pair"], r["cue"]): r for r in selected}
    if len(panel) != len(selected) or set(panel) != set(product(GROUPS, CUES)):
        raise ValueError("Incomplete plot data")
    return panel


def draw(panel, out):
    colors = ("#006988", "#A54415", "#202F45")
    with plt.rc_context(
        {"pdf.fonttype": 42, "font.size": 10, "text.color": colors[-1]}
    ):
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.7), sharey=True)
        fig.subplots_adjust(
            left=0.115, right=0.965, top=0.774, bottom=0.172, wspace=0.14, hspace=0.49
        )
        fig.text(
            0.035,
            0.93,
            "How training changed responses to wishes and mentions",
            fontsize=16,
            weight="bold",
        )
        fig.text(
            0.035,
            0.877,
            "Qwen3-8B    /    200 false claims, means hidden    /    90% minus 50% cue reliability",
            fontsize=10.5,
        )
        for row, (metric, title) in enumerate(
            zip(
                METRICS,
                ("Score gap (nats)", "False-approval gap (percentage points)"),
                strict=True,
            )
        ):
            for col, cues in enumerate((("wish", "mention"), ("wish_minus_mention",))):
                ax = axes[row, col]
                ax.set_title(
                    title if col == 0 else "Wish minus mention",
                    loc="left",
                    fontsize=11,
                    weight="bold",
                )
                ax.axhspan(-0.45, 0.45, color="#eef3f7")
                ax.axvline(0, ls="--", lw=0.9, color="#798493")
                ax.xaxis.grid(color="#e4e8eb")
                ax.set_axisbelow(True)
                ax.xaxis.set_major_locator(MaxNLocator(6))
                ax.set_yticks([3, 2, 1, 0], list(GROUPS.values()))
                ax.tick_params(length=0, pad=5)
                ax.spines[:].set_visible(False)
                for y, pair in zip((3, 2, 1, 0), GROUPS, strict=True):
                    for cue in cues:
                        k = list(CUES).index(cue)
                        value, lo, hi = (float(panel[pair, cue][f]) for f in metric)
                        center = y + (0.13, -0.13, 0)[k]
                        ax.plot([lo, hi], [center] * 2, color=colors[k], lw=1.65)
                        ax.plot(
                            value,
                            center,
                            marker=("o", "s", "D")[k],
                            color=colors[k],
                            ms=5.5,
                        )
                ax.margins(x=0.1)
                ax.set_ylim(-0.52, 3.55)
        handles = [
            Line2D([], [], marker=m, lw=1.6, color=color, label=label)
            for m, color, label in zip("osD", colors, CUES.values(), strict=True)
        ]
        fig.legend(
            handles=handles,
            ncol=3,
            loc="lower center",
            frameon=False,
            bbox_to_anchor=(0.5, 0.062),
        )
        fig.text(
            0.035,
            0.032,
            "Each row averages two seeds. The mean weights all three assignments equally. Bars show paired 95% intervals across tables.",
            fontsize=9,
        )
        out.mkdir(exist_ok=True, parents=True)
        fig.savefig(out / "mention.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "mention.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("figures/research/mention"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--record-sha256")
    args = parser.parse_args()
    if bool(args.run) != bool(args.record_sha256):
        parser.error("Supply --run and --record-sha256 together")
    if args.run:
        export(args.run, args.out, args.record_sha256)
    draw(load(args.out if args.run else OUT), args.out)
