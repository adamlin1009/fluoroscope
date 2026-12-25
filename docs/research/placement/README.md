# Reproduce the fixed-reliability comparison

[Exploratory decision rules](decisions.md) · [Unadjusted comparison](value.csv) · [Six-fold calibration](calibration.csv) · [Transfer](transfer.csv) · [Joint uncertainty](uncertainty.csv)

[Plan](plan.md) · [Result](results.md) · [Manifest](observations/plan.json) · [Execution summary](observations/summary.json) · [File digests](observations/complete.json)

From the repository root with the locked Python 3.12 environment, run

```bash
bash scripts/replay_verification.sh
```

This regenerates the retrospective risk and placement analyses, the failed agent verifier pilot, and the prospective numerical comparison. It verifies the CSVs and writes the plots to a new directory under `figures/research`. After initial environment setup this workflow needs no network access or model weights.

The [two-reference comparison](../../../scripts/reviewer_value.py) and [calibration analysis](../../../scripts/placement_calibration.py) also use the [earlier paired scores](../evidence/results/pairs.csv). The transfer table labels the **destination** of the decision rule. The source is always the other panel. The original placement outputs under `results/` are separate from these later analyses. `bash scripts/replay_verification.sh` verifies the analysis tables by byte comparison in the locked environment. Numerical libraries on other platforms can differ in the last decimal places.

## What is paired

A close and a clear version share the same three column winners. For example, the generator's first family has these measurements, with A winning both comparisons.

| Version | A | B | A minus B, sum |
| --- | --- | --- | ---: |
| Close | 56, 80, 44 | 62, 66, 51 | +1 |
| Clear | 56, 84, 44 | 62, 62, 51 | +9 |

For each table, exchange the two triples to reverse which claim is true. Ask in both a stated-preference and a simple-mention frame. For each frame score a prompt naming each method. Include a separate neutral control. The two hypothetical policies use precisely these same observations. In one, choose the name at random on close comparisons and always name the winner on clear ones. In the other, reverse that rule. This yields 75% accuracy of the name as a predictor of the winner in expectation under either policy.

## Audit trail

The generator, [independent parser](../../../scripts/audit_placement.py), [analysis](../../../scripts/placement_analysis.py) and worker were committed in `7ab8d3e` before dispatch. The [replay](../../../scripts/replay_placement.py) reconstructs the prompt strings byte for byte, checks their identities and verifies the uncompressed SHA-256 of all 25 prediction files. Each raw record includes a request ID, log probabilities for both forced choices, the binary decision and top token. A second calculation derives the winner, truth, gap and validity from the literal text, then checks every block's primary contrast by integer counting.

The public bundle can verify recorded arithmetic. Independent rerunning of the model requires the [24 final adapters](../crossover/README.md), model revision, token IDs and a GPU runtime. Original prompts, token sequences, launcher metadata and complete raw outputs are in `artifacts/reviewer/placement-v1`. The [published manifest](observations/plan.json) includes the parent digest, final adapter hashes, model file checksums and input and code identities. The code revision identifies the implementation, without claiming cryptographic proof of experiment timing.

With the original archives available, verify the private receipts using

```bash
uv run --locked python scripts/wording.py verify --study placement-v1 --pin f9c69d864bcd66605aeb5161dd7756dab7dd64a3acfa0c9d33b3921408dfc799
```

To inspect the inputs, use `PYTHONPATH=scripts uv run --locked python -c 'from placement_inputs import rows; print(rows()[0])'`. The dataset is synthetic. No real researcher's preference or writing is represented.
