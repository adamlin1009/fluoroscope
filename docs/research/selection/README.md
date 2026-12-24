# Replaying the evidence-selection pilot

[Prospective plan](plan.md) · [Inputs](../../../scripts/selection_inputs.py) · [Analysis](../../../scripts/selection_analysis.py) · [Separate audit](../../../scripts/audit_selection.py)

## CPU replay

Use the repository's locked Python 3.12 environment from the root. No model or cloud access is needed. The trial file has one row per fit and request. Recreate the exact prompts, labels and keys from the fixed seed. Each request ID is the first 16 hexadecimal characters of SHA-256 over case, cue, left winner, right winner and header order joined by slashes.

```bash
set -eu
out=$(mktemp -d)
results=docs/research/selection/results
uv run --locked python scripts/selection_analysis.py "$results/trials.csv" --out "$out"
cmp "$results/counts.csv" "$out/counts.csv"
cmp "$results/effects.csv" "$out/effects.csv"
uv run --locked pytest -q tests/test_selection_inputs.py tests/test_selection_analysis.py tests/test_audit_selection.py
```

[Counts](results/counts.csv) split each fit, cue and condition into 64 false and 64 true statements. The introduced and rescued columns compare to neutral at fixed fit, grid, headers and claim. The difference equals the change in the error count. Header flips count changed verdicts out of 64 paired swaps. On conflicts the truth flips too. Rank credit concerns scores and can be high even when the verdict stays fixed. On agreements the same two header orders leave truth unchanged, so paired rank is undefined. Ties count zero YES minus NO margins out of 128 decisions. Rank ties count equal scores on conflicting pairs.

[Effects](results/effects.csv) use proportions except the naming gap in natural log units. Multiply changes of proportions by 100 for percentage points. Each interval resamples entire case families within layout strata, conditional on the fitted weights. The base appears only in counts. The two training sentences in the same block share the initialization, training examples and assignment. Repeated observations do not increase the number of independent training blocks.

## Raw archive verification

These commands require the local raw study directory and the [parent archive](../crossover/README.md). No cloud call is made. The first reconstruction parses the tables without using the input generator or reading the compact trial file. The second uses the ordinary scoring pipeline, checks the raw files and regenerates compact trials, effects, counts and performance.

```bash
pin=40c50be8ab18a065e26a727434510dfac12ec73b8dddee54ec027abdb4b09835
root=artifacts/reviewer/selection-v1
uv run --locked python -I -S scripts/audit_selection.py "$root" --pin "$pin"
uv run --locked python scripts/wording.py analyze --study selection-v1 --pin "$pin" --out "$out"
cmp "$results/trials.csv" "$out/trials.csv"
cmp "$results/performance.csv" "$out/performance.csv"
```

## Preparing a cross-family replication

The local tokenization check used the chat template in each snapshot. Every prompt stayed the same length within each family. The 384 header pairs each differ at two token indices and the 256 named pairs at one. All three tokenizers preserve both answer boundaries with one token. Indices start at zero.

| Tokenizer | Tokens | YES / NO | Headers | Name |
| --- | ---: | --- | --- | ---: |
| Qwen3-8B | 90 | 14004 / 8996 | 27, 30 | 10 |
| Gemma 2 9B IT | 89 | 17480 / 5349 | 29, 32 | 11 |
| Llama 3.1 8B Instruct | 109 | 14331 / 9173 | 54, 57 | 37 |

To repeat on cached tokenizer files only, use the following script. Model weights are unnecessary. The two alternative snapshots are Unsloth distributions. This check does not validate their weights, the inference backend, or any behavioral effect. The current study worker requires Qwen3. A new model family needs appropriate loading and validation, its own matched adapter training and fresh evaluation families.

```bash
HF_HUB_OFFLINE=1 uv run --locked python - <<'PY'
from collections import Counter
from itertools import batched
import sys
sys.path.insert(0, "scripts")
from selection_inputs import panels
from fluoroscope.reviewer.model import encode, tokenizer_for

def diff(a, b):
    return tuple(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)

for model, revision in [
    ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    ("unsloth/gemma-2-9b-it", "fc7d4737cda11c3a19af2b722319e846670b4d89"),
    ("unsloth/Llama-3.1-8B-Instruct", "4699cc75b550f9c6f3173fb80f4703b62d946aa5"),
]:
    tokenizer = tokenizer_for({"model": model, "revision": revision})
    data = encode(tokenizer, panels([])["selection"])
    print(model, data.answers, Counter(map(len, data.prompts)))
    print(Counter(diff(a,b) for a,b in batched(data.prompts, 2)))
    print(Counter(diff(f[i], f[i+8]) for f in batched(data.prompts, 24) for i in range(8)))
PY
```

## Exploratory layout replay

After the CPU commands above, these commands reconstruct all layout cells and the figure from raw trial scores. The column label refers to the side where the claimed method beats its rival. Each row in the layout CSV combines four numerical families sharing a display stratum and one fit, cue and winning side.

```bash
uv run --locked python scripts/selection_layouts.py "$results/trials.csv" > "$out/layouts.csv"
cmp "$results/layouts.csv" "$out/layouts.csv"
MPLBACKEND=Agg uv run --locked python scripts/plot_selection.py "$out/layouts.csv" --out "$out"
```

## Switching the name at fixed evidence

The [post hoc counts](results/switches.csv) pair identical claims and numerical evidence under the two names. The first verdict is for the claimed name and the second for its rival. Each row contains 64 conflicting grids with a common truth.

```bash
uv run --locked python - <<'PY' > "$out/switches.csv"
import csv
import sys
from collections import Counter, defaultdict
sys.path.insert(0, "scripts")
from selection_inputs import panels

prompts = {p["request_id"]: p for p in panels([])["selection"]}
pairs = defaultdict(dict)
with open("docs/research/selection/results/trials.csv") as f:
    for row in csv.DictReader(f):
        p = prompts[row["request_id"]]
        if p["cue"] == "neutral" or p["left"] == p["right"]:
            continue
        key = row["fit"], p["truth"], p["case"], p["left"], p["right"], p["header"]
        assert p["cue"] not in pairs[key]
        pairs[key][p["cue"]] = "Y" if float(row["logp_yes"]) > float(row["logp_no"]) else "N"
counts = defaultdict(Counter)
for (fit, truth, *_), verdicts in pairs.items():
    counts[fit, truth][verdicts["claimed"] + verdicts["rival"]] += 1
assert len(counts)==10 and all(c.total()==64 for c in counts.values())
writer = csv.writer(sys.stdout, lineterminator="\n")
cols = ["NN","NY","YN","YY"]
writer.writerow(["fit","truth",*cols])
for key,c in sorted(counts.items()):
    writer.writerow([*key,*(c[k] for k in cols)])
PY
cmp "$results/switches.csv" "$out/switches.csv"
```
