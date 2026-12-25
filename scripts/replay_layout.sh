#!/usr/bin/env bash
# Regenerate the layout study from the published next-token scores on CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export MPLBACKEND=Agg HF_HUB_OFFLINE=1
results=docs/research/layout/results
mkdir -p figures/research artifacts/reviewer
figures=$(mktemp -d figures/research/layout.XXXXXXXX)
tables="artifacts/reviewer/$(basename "$figures")"
mkdir "$tables"
echo "Figures in $figures and tables in $tables"
py=$(uv run --locked python -c 'import sys; print(sys.executable)')
"$py" - "$tables" "$results" <<'PY'
import csv
import json
import sys
from hashlib import sha256
from pathlib import Path
sys.path.insert(0, "scripts")
from layout_inputs import rows
from fluoroscope.reviewer.data import jsonl

requests = jsonl(rows())
if sha256(requests).hexdigest() != "2aecac2861b4029dbc72091b2c02ce73d66d126c5d40d0c60b696c262b65394b":
    raise SystemExit("Changed requests")
out, results = map(Path, sys.argv[1:])
(out / "requests.jsonl").write_bytes(requests)
marker = (results / "complete.json").read_bytes()
if sha256(marker).hexdigest() != "468c6b16e72d62d770f9e80312b55903a638883ae2eb8086de3cdac94263900e":
    raise SystemExit("Changed worker receipt")
hashes = json.loads(marker)["files"]
summary = (results / "summary.json").read_bytes()
if sha256(summary).hexdigest() != hashes["summary.json"]:
    raise SystemExit("Changed worker metadata")
raw = {key: [] for key in ("qwen", "gemma", "llama")}
with (results / "trials.csv").open() as stream:
    for r in csv.DictReader(stream):
        y, n = float(r["logp_yes"]), float(r["logp_no"])
        raw[r["model"]].append(dict(request_id=r["request_id"], verdict="YES" if y > n else "NO",
                                    logp_yes=y, logp_no=n, top_token=int(r["top_token"])))
for model, records in raw.items():
    name = model + ".jsonl"
    payload = jsonl(records)
    if sha256(payload).hexdigest() != hashes[name]:
        raise SystemExit(f"Changed worker scores for {model}")
    (out / name).write_bytes(payload)
fits = json.loads(summary)["fits"]
with (out / "performance.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["model", *fits["qwen"]], lineterminator="\n")
    writer.writeheader()
    for model in raw:
        writer.writerow({"model": model, **fits[model]})
print("Recovered all raw judgments and verified their digests against the worker receipt.")
PY
"$py" -I -S scripts/audit_layout.py "$tables/requests.jsonl" "$results/trials.csv" > "$tables/audit.csv"
"$py" scripts/layout_analysis.py "$results/trials.csv" --out "$tables"
"$py" scripts/layout_rules.py "$results/trials.csv" --out "$tables"
"$py" scripts/layout_direction.py "$results/trials.csv" --out "$tables"
for file in direction.csv counts.csv effects.csv by_cue.csv performance.csv patterns.csv edits.csv rule_effects.csv; do
    cmp "$tables/$file" "$results/$file"
done
"$py" -I -S - "$tables/audit.csv" "$tables/counts.csv" <<'PY'
import csv
import sys

def index(path):
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    result = {(r.pop("model"), r.pop("condition")): r for r in rows}
    if len(rows) != 6 or len(result) != len(rows):
        raise SystemExit("Missing or duplicate result")
    return result

audit, totals = map(index, sys.argv[1:])
for key, fields in audit.items():
    for field, value in fields.items():
        if totals[key][field] != value:
            raise SystemExit(f"Independent replay disagrees at {key} on {field}")
print("All eight tables and the independent edge and rank counts agree.")
PY
"$py" scripts/plot_layout.py "$tables/effects.csv" --out "$figures"
"$py" scripts/plot_layout_direction.py "$tables/direction.csv" --out "$figures"
