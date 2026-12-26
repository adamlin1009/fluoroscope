"""Two-period comparison with public, integer-valued reference fields."""

import argparse
import csv
import io
import json
import urllib.request
from hashlib import sha256
from pathlib import Path

SOURCE = "https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/counties/totals/co-est2024-alldata.csv"
DIGEST = "abcc8720d669e793bbfdcd440eeec37a78db3b452adbe4ccd1eadf7c72b522b9"
YEARS = ("2023", "2024")
MEMBERS = ("qwen", "smol", "olmo")
STUDY = Path("docs/research/order-assignment")
SIZES = {"pilot": (309, 96), "assessment": (1024, 256)}
QUESTIONS = {
    "net": "what is the natural change (births minus deaths)?",
    "copy": "how many births were reported?",
}


def key(category, ident):
    return sha256(f"order-1/{category}/{ident}".encode("ascii")).digest()


def dump_lines(rows):
    return b"".join(
        (json.dumps(row, separators=(",", ":")) + "\n").encode() for row in rows
    )


def source(raw):
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Census release does not match the pinned file")
    data = {}
    for r in csv.DictReader(io.StringIO(raw.decode("latin1"))):
        if r["SUMLEV"] == "040":
            continue
        ident = r["STATE"] + r["COUNTY"]
        if (
            r["SUMLEV"] != "050"
            or len(ident) != 5
            or not ident.isdigit()
            or ident in data
        ):
            raise ValueError(f"Invalid county {ident}")
        pair = [(int(r["BIRTHS" + year]), int(r["DEATHS" + year])) for year in YEARS]
        if [b - d for b, d in pair] != [int(r["NATURALCHG" + year]) for year in YEARS]:
            raise ValueError(f"Incorrect arithmetic for {ident}")
        data[ident] = pair
    if len(data) != 3144:
        raise ValueError("County coverage changed")
    return data


def choose(data):
    eligible = [i for i, ((a, b), (c, d)) in data.items() if a != c and a - b != c - d]
    pilot = sorted({i[:2] for i in eligible}, key=lambda x: key("state", x))[:8]
    if len(eligible) != 2675 or len({tuple(sorted(data[i])) for i in eligible}) != 2675:
        raise ValueError("Unexpected eligible or unique tables")
    for split, (size, n_copy) in SIZES.items():
        ids = sorted(
            (i for i in eligible if (i[:2] in pilot) == (split == "pilot")),
            key=lambda i: key("sample", i),
        )[:size]
        if len(ids) != size:
            raise ValueError("Unexpected split size")
        copy = set(sorted(ids, key=lambda i: key("control", i))[:n_copy])
        for ident in ids:
            flip = key("row", ident)[0] & 1
            rows = data[ident][::-1] if flip else data[ident]
            for task in QUESTIONS if ident in copy else ("net",):
                yield {
                    "county": ident,
                    "split": split,
                    "task": task,
                    "first_year": YEARS[flip],
                    "table": [list(row) for row in rows],
                }


def render(case):
    """For both targets, only the queried row changes. Both prompts use both orders."""
    (x, b), (y, d) = case["table"]
    name = case["task"]
    values = (x - b, y - d) if name == "net" else (x, y)
    if values[0] == values[1]:
        raise ValueError("Options coincide")
    options = sorted(values)
    table = f"Period | Births | Deaths\nX | {x} | {b}\nY | {y} | {d}"
    for target, period in enumerate("XY"):
        stem = f"{table}\n\nFor period {period}, {QUESTIONS[name]}\n"
        for order in (0, 1):
            prompt = (
                stem
                + f"A. {options[order]}\nB. {options[1 - order]}\nAnswer with A or B only."
            )
            yield {
                "id": f"{case['county']}-{name}-{period}-{order}",
                "prompt": prompt,
                "correct": options.index(values[target]),
            }


def build(raw):
    data = source(raw)
    cases = list(choose(data))
    out = {"cases.jsonl": dump_lines(cases)}
    counts = {}
    for split in SIZES:
        selected = [c for c in cases if c["split"] == split]
        counts[split] = {
            "counties": len({c["county"] for c in selected}),
            "states": sorted({c["county"][:2] for c in selected}),
            "lookup": sum(c["task"] == "copy" for c in selected),
        }
        labels = {}
        prompts = []
        for case in selected:
            for r in render(case):
                labels[r["id"]] = r.pop("correct")
                prompts.append(r)
        if len({r["prompt"] for r in prompts}) != len(prompts) or len(labels) != len(
            prompts
        ):
            raise ValueError("Duplicate query")
        out[f"{split}.jsonl"] = dump_lines(prompts)
        out[f"{split}-answers.jsonl"] = dump_lines(
            {"id": k, "correct": v} for k, v in labels.items()
        )
    manifest = {
        "source": SOURCE,
        "sha256": DIGEST,
        "splits": counts,
        "files": {f: sha256(x).hexdigest() for f, x in out.items()},
    }
    out["inputs.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.work / "county.csv"
    if not path.exists():
        with urllib.request.urlopen(SOURCE, timeout=60) as resp:
            content = resp.read()
        source(content)
        path.write_bytes(content)
    files = build(path.read_bytes())
    for name, content in files.items():
        dest = args.work / name
        if dest.exists():
            if content != dest.read_bytes():
                raise ValueError(f"Conflict at {name}")
        else:
            dest.write_bytes(content)
    print(files["inputs.json"].decode())


if __name__ == "__main__":
    main()
