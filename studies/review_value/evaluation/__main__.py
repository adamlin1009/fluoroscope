"""Offline local evaluation of an already sealed and checked join."""

import argparse
import json
from pathlib import Path

from . import analyze
from .schema import CPU_PRICE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("join", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--links", type=Path)
    p.add_argument("--cpu-usd-per-s", type=float, default=CPU_PRICE)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new aggregate output file")
    links = json.loads(args.links.read_text()) if args.links else ()
    with args.join.open(encoding="utf-8") as f:
        result = analyze((json.loads(s) for s in f), links=links, cpu_usd_per_s=args.cpu_usd_per_s)
    text = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
    with args.out.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
