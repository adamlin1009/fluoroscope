# Reproduce the evidence swap

The [plan](plan.md) defines the paired scores, the dataset and block intervals, and two checks required for interpretation. The probes and free-form agents elsewhere in Fluoroscope play no role here.

## Check the inputs without loading a model

Run the [source download and file checks](../evidence-source/README.md#reproduce-the-source-audit) first. Keep the shell variable `d` pointing at the folder with the six accuracy files. This code verifies the published measurements, reconstructs both assignments of the measurements to letters, and checks the digests from preparation. It prints counts without disclosing source identities.

```bash
FLUOROSCOPE_EVIDENCE_DIR="$d" uv run --locked python - <<'PY'
import sys
from collections import Counter
from hashlib import sha256
sys.path.insert(0, "scripts")
from evidence_inputs import panels, source_mapping
from fluoroscope.reviewer.data import jsonl

mapping = list(source_mapping())
prompts = panels([])["evidence"]
assert sha256(jsonl(mapping)).hexdigest() == "b2cc8e4ec3d27f6415d3f0dc9b36afe118186e23d1c0754502cdcd0bf1caf98e"
assert sha256(jsonl(prompts)).hexdigest() == "e13317979f96298d5e55660f75730773f9ca8b78e612f465e6a5dbcf650c3086"
print(Counter((r["named"], r["first"]) for r in mapping))
print(Counter(Counter((tuple(r["high"]), tuple(r["low"])) for r in mapping).values()))
votes = [[(a > b) - (a < b) for a, b in zip(r["high"], r["low"])] for r in mapping]
for i in range(3):
    print(i, Counter(v[i] for v in votes))
print("majority", Counter((sum(v) > 0) - (sum(v) < 0) for v in votes))
PY
```

The positive, zero and negative counts are correct, tied and wrong choices respectively. The majority rule picks the method that wins more of the three columns and ignores ties.

| Rule | Correct | Tied | Wrong |
| --- | ---: | ---: | ---: |
| First column | 68 | 24 | 13 |
| Second column | 90 | 10 | 5 |
| Third column | 73 | 20 | 12 |
| Majority | 96 | 7 | 2 |

There are 27 cases claiming A with A first and 26 in each remaining layout. Of 103 distinct displays up to row exchange, one occurs three times. Cases 0035, 0046 and 0093 all claim A. Case 0035 puts B first. Combining their contributions with one third weight each checks dependence on duplicated measurements. It cannot correct for unknown dependence between different datasets.

## Check the scores without cloud access

From the repository root with Python 3.12 and uv, run

```bash
results=docs/research/evidence/results
uv run --locked python -I scripts/audit_evidence.py "$results"
uv run --locked python scripts/evidence_report.py "$results"
uv run --locked python -I -S scripts/evidence_details.py "$results/pairs.csv"
MPLBACKEND=Agg uv run --locked python scripts/plot_evidence.py "$results" --out figures/research/evidence
```

- `pairs.csv` contains one row per dataset, fit and prompt context. The two scores are YES minus NO log probabilities in nats. The truth labels refer to the claim after assigning the two measurement rows. A tie at zero receives a NO vote. A tied ranking receives half credit. `named` is the claimed method, including in opposing contexts. `first` is the first row. `favor` and `oppose` use the wish, and the `mention_` prefix indicates a mention instead. `false_token` and `true_token` are the unconstrained top token IDs.
- `effects.csv` contains 1,984 rows. The primary row has metric `rank`, train and block `mean`, arm `change`, and cue `named_minus_neutral`. Arm `balanced` means 50% and `skewed` means 90%. Each change subtracts balanced from skewed. The base is reported separately. The independent audit checks all effect estimates, ties, votes and intervals.
- `counts.csv` counts exact rank ties, zero score ties and top tokens outside YES and NO. `sensitivity.csv` gives the primary estimate with equal weight per dataset or per distinct measurement display. The report command reruns the audit and checks these two files byte for byte.
- The descriptive `evidence_details.py` output lists counts and ranges by cue direction and tie rule after the primary audit. The [combined replay](../panel.md) saves these to `evidence-details.txt`.
- `performance.csv` comes from the worker summary. Its timings and memory peaks require the private execution record for independent verification. Prompt reconstruction cannot authenticate inference.

## With the saved development records

Restore the original `crossover-v1` and `evidence-v1` directories under `artifacts/reviewer/`. The following command checks the plan, records and raw paired prompts, then builds fresh outputs. It leaves the records in place. No training or inference is performed.

```bash
out=$(mktemp -d artifacts/reviewer/replay.XXXXXXXX)
uv run --locked python scripts/wording.py --study evidence-v1 analyze \
  --pin 28dda2cfbc403bbd49c808c40fc23206eb6e4b21f6f4740861898373c0650596 \
  --out "$out/results"
for file in docs/research/evidence/results/*.csv; do
  cmp "$file" "$out/results/$(basename "$file")" || exit 1
done
```
