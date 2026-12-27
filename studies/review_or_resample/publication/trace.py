"""Resolve numerical references in both reports and record their exact public inputs."""

import csv
import math
import re

from .evidence import HERE, V, X, SOURCES, digest, interval, load_file, number
from .manuscript import replace

SOURCES_EXTRA = {
    "diagnostics": X / "results/diagnostics.json",
    "compute": X / "results/compute.json",
    "technical": X / "predictions/technical.json",
    "primary_totals": X / "results/primary_totals.json",
    "receipt": X / "predictions/joint.json",
    "counts": X / "results/denominators.json",
    "workcheck": X / "results/raw_audit.json",
    "loss": X / "results/loss.json",
}
FIELD = re.compile(r"\[\[([A-Za-z0-9_.-]+)\]\]")


def path_for(name):
    if name in SOURCES_EXTRA:
        return SOURCES_EXTRA[name]
    path = X if SOURCES[name] == "x" else V
    suffix = ".json" if name.startswith("audit_") else ".json.xz"
    return path / "results" / (name + suffix)


def at(data, keys):
    for key in keys:
        data = data[int(key)] if isinstance(data, list) else data[key]
    return data


def format_fact(value, scale, shape, digits):
    if shape == "integer":
        if type(value) is not int or scale != 1 or digits != 0:
            raise ValueError("Expected an integer tally")
        return f"{value:,}"
    if shape in ("paired", "range"):
        if (
            not isinstance(value, list)
            or len(value) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
        ):
            raise ValueError("Missing or non-finite interval")
        if value[1] > value[2]:
            raise ValueError("Reversed endpoints")
        return interval([v * scale for v in value], digits, shape == "paired")
    if (
        shape not in ("plain", "signed")
        or type(value) not in (int, float)
        or not math.isfinite(value)
    ):
        raise ValueError("Malformed estimate")
    return number(value * scale, digits, shape == "signed")


def resolve(e, lines, source, reading):
    values = {}
    results = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        name, address, factor, mode, places, unit = line.split()
        report, *keys = address.split("/")
        if (
            not FIELD.fullmatch("[[" + name + "]]")
            or name in values
            or unit.startswith(("=", "+", "-", "@"))
        ):
            raise ValueError("Check name, units or duplicate")
        values[name] = (report, keys, factor, mode, places, unit)
    cache = dict(e.raw)
    hashes = {}

    def sub(key, where):
        report, keys, factor, mode, places, unit = values[key]
        file = path_for(report)
        if report not in hashes:
            hashes[report] = digest(file)
        if report not in cache:
            cache[report] = load_file(file)
        v = at(cache[report], keys)
        shown = format_fact(v, float(factor), mode, int(places))
        path = "/".join(keys)
        out = v if isinstance(v, list) else [v, None, None]
        results.append(
            dict(
                location=where,
                metric=key,
                artifact=file.name,
                path=path,
                original=out[0],
                low=out[1],
                high=out[2],
                factor=factor,
                display_units=unit,
                displayed=shown,
                sha256=hashes[report],
            )
        )
        return shown

    def render(text, where, tex):
        def fill(m):
            s = sub(m[1], where)
            return replace(s) if tex else s

        text = FIELD.sub(fill, text)
        if "[[" in text:
            raise ValueError("Unresolved numerical entry in " + where)
        return text

    for path in sorted(source.glob("*.tex")):
        old = path.read_text()
        new = render(old, path.name, True)
        if old != new:
            path.write_text(new, encoding="utf-8")
    resolved = {k: render(v, "web/" + k, False) for k, v in reading.items()}
    unused = set(values) - {r["metric"] for r in results}
    if unused:
        raise ValueError(f"Unreferenced display fields {sorted(unused)}")
    return resolved, results


def trace(e, source, reading, table):
    specs = (HERE / "measures.txt").read_text().splitlines()
    rendered, rows = resolve(e, specs, source, reading)
    if not rows:
        raise ValueError("No traceable measurements")
    with (table / "reported_numbers.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rendered
