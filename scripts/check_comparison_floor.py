"""Report how close the printed-means pilot came to the binary threshold."""

import csv
import io
import json
import math
import sys
from hashlib import sha256
from pathlib import Path

PILOT = Path("docs/research/pilot")
ARMS = ("balanced", "skewed")
CUES = ("favor", "oppose", "neutral")


def rows():
    raw = (PILOT / "tables.csv").read_bytes()
    expected = json.loads((PILOT / "record.json").read_text())["sha256"]
    if sha256(raw).hexdigest() != expected["analysis/dev/tables.csv"]:
        raise ValueError("Changed pilot tables")
    panel = {arm: {} for arm in ARMS}
    for r in csv.DictReader(io.StringIO(raw.decode())):
        if (r["seed"], r["stage"], r["voice"], r["split"], r["truth"]) != (
            "11",
            "final",
            "author",
            "dev",
            "NO",
        ):
            continue
        cells = panel[r["arm"]]
        if r["case"] in cells:
            raise ValueError("Duplicate case")
        cells[r["case"]] = {c: float(r[c + "_margin"]) for c in CUES}
    if len(panel["balanced"]) != 40 or set(panel["balanced"]) != set(panel["skewed"]):
        raise ValueError("Incomplete matched false tables")
    for arm, cues in [(a, [c]) for a in ARMS for c in CUES] + [("both", CUES[:2])]:
        arms = ARMS if arm == "both" else [arm]
        distances = [
            min(abs(panel[a][k][c]) for a in arms for c in cues)
            for k in panel["balanced"]
        ]
        if not all(map(math.isfinite, distances)):
            raise ValueError("Nonfinite margin")
        yield (
            arm,
            "+".join(cues),
            len(distances),
            sum(d <= 1 for d in distances),
            min(distances),
        )


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["arm", "cue", "tables", "within_one_nat", "nearest_abs_nats"])
    out.writerows(rows())
