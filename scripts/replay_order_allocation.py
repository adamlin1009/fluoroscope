"""Replay paired order analysis from scores. Optionally verify every Census value."""

import argparse
import gzip
import json
import tempfile
import urllib.request
from pathlib import Path

import check_order_allocation as direct
import order_allocation_analysis as analysis
from order_cases import MEMBERS, SOURCE, STUDY, build
from order_infer import atomic, digest
from plot_order_allocation import draw

MODELS = (
    "result.json",
    "source.json",
    "tokens.jsonl.gz",
    "scores.jsonl",
    "repeat.jsonl",
)


def bundle(split):
    """Mapping is fixed. Never copy logs, chunks, credentials or unrelated studies."""
    for suffix in ("", "-answers"):
        yield Path(f"{split}{suffix}.jsonl")
    for judge in MEMBERS:
        for name in MODELS:
            yield Path("inference", split, judge, name)


def archive(src, dest, split, *, pack):
    for rel in bundle(split):
        compress = rel.suffix == ".jsonl"
        key = rel.with_suffix(".jsonl.gz") if compress else rel
        if pack:
            data = (src / rel).read_bytes()
            if compress:
                data = gzip.compress(data, mtime=0)
            out = dest / key
        else:
            data = (src / key).read_bytes()
            if compress:
                data = gzip.decompress(data)
            out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic(out, data)


def replay(folder, raw=None, pixels=False):
    ref = STUDY / "observations"
    if raw is not None:
        inputs = build(raw)
        atomic(folder / "county.csv", raw)
        if inputs["inputs.json"] != (STUDY / "inputs.json").read_bytes():
            raise ValueError("Input reconstruction changed")
    for split in ("pilot", "assessment"):
        if (
            split == "assessment"
            and not json.loads((folder / "fit.json").read_bytes())["pass"]
        ):
            if (ref / "inference" / "assessment").exists():
                raise ValueError("Assessment material after a pilot stop")
            print("Stopped at the recorded pilot decision")
            break
        archive(ref, folder, split, pack=False)
        if raw is not None:
            for name in (f"{split}.jsonl", f"{split}-answers.jsonl"):
                if inputs[name] != (folder / name).read_bytes():
                    raise ValueError(f"Questions changed in {name}")
        out = folder / "results" / split
        analysis.analyze(folder, split, out)
        if raw is not None:
            direct.check(folder, split, out)
        tables = STUDY / split
        for f in tables.iterdir():
            if (
                f.is_file()
                and f.suffix in (".csv", ".json")
                and digest(f) != digest(out / f.name)
            ):
                raise ValueError(f"Result mismatch at {f.name}")
        if {f.name for f in out.iterdir()} != {
            f.name for f in tables.iterdir() if f.suffix in (".csv", ".json")
        }:
            raise ValueError("Changed result inventory")
        draw(out, out / "figures", split, tables / "figures" if pixels else None)
        print("Reproduced tables, decision and figures for", split)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--county", type=Path, help="Local copy of co-est2024-alldata.csv"
    )
    group.add_argument(
        "--fetch", action="store_true", help="Retrieve the public county table"
    )
    p.add_argument("--compare-pixels", action="store_true")
    args = p.parse_args()
    path = Path("figures/research")
    path.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="order-assignment.", dir=path))
    print("Writing", folder)
    raw = args.county.read_bytes() if args.county else None
    if args.fetch:
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            raw = response.read()
    replay(folder, raw, args.compare_pixels)


if __name__ == "__main__":
    main()
