# Reproduce the wording comparison

[Results](results.md) · [Working plan](plan.md) · [Parent adapters and tables](../crossover/README.md) · [Research history](../log.md)

Run from the repository root. The local study lives in `artifacts/reviewer/wording-v1`. The parent is `artifacts/reviewer/crossover-v1`. Keep both directories and the returned receipts. The raw comparisons and plots use Python 3.12 from the project lock. Keep the separate Modal SDK out of the model environment.

## From verified local outputs

Use the study digest recorded before launch. Pick a new output directory for every replay.

```bash
PIN=1c59b5f386b9fcac24969a3a4ff2112d700d8d4e7640d7389e76d903ae08e13b
MPLBACKEND=Agg HF_HUB_OFFLINE=1 uv run --locked python scripts/wording.py analyze --pin "$PIN" --out figures/research/wording-replay
```

The command checks all returned file hashes and identities, validates every decision, reconstructs the signed effects from the log probabilities and runs a second implementation. It compares repeated scores with the previous 24 sets of predictions, exports all direct checks and draws the figure. It requires the archived inputs, local parent fits and both sets of raw scores. It makes no model calls.

## From compact CSVs

```bash
d=docs/research/wording/results
python3 -I -S scripts/audit_wording.py "$d"
MPLBACKEND=Agg uv run --locked python scripts/plot_wording.py "$d/effects.csv" figures/research/wording-figure
```

The standard-library replay checks the 266 effect rows and both interval calculations using paired per-table changes and cell means. It cannot verify the original weights, absolute score levels or prompt identities. For that, use the raw outputs.

## Scoring on Modal

These commands are for a **new** reproduction with the [pinned parent study](../crossover/protocol.md) already present locally and in its Modal volumes. The cached base and trained adapters are read-only. Preparation uses the original local tokenizer. A repeat in a different workspace must use its own parent digest, adapter locations and plan digest. Keep previous outputs. The runner refuses to reuse its output path.

```bash
PARENT=c88800ac9b606beb2779cfb073a0d3907e5aafd10fb403799d81592e7a2858e7
HF_HUB_OFFLINE=1 uv run --locked python scripts/wording.py prepare --pin "$PARENT"
# Record the printed digest in PIN and compare the inputs before submission.
wording_cloud() { uv run --no-project --python 3.12 --with 'modal==1.7.1' python -B -u scripts/wording.py "$@"; }
wording_cloud check --pin "$PIN"
# Check active apps, available credits, current rates and the workspace spend limit first.
# Submission is billable. This example assumes a verified limit of USD 20.
wording_cloud submit --pin "$PIN" --verified-spend-limit 20
wording_cloud fetch --pin "$PIN"
```

If the call is pending, repeat only the fetch. A successful retrieval checks the returned receipt and every file before moving the result to `cuda/`. The app has a single GPU worker, a 35-minute execution timeout and no requested retries. Keep partial outputs and diagnose any failure before considering another launch.
