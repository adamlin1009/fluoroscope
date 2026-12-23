# Replay the fresh-table comparison

[Results](results.md) · [Question, predictions and exact sentences](plan.md) · [Training protocol](../crossover/protocol.md) · [Preceding order comparison](../ensemble/results.md)

## Raw reproduction

Restore the private `crossover-v1` and `transfer-v1` archives under `artifacts/reviewer/`. Use Python 3.12 and the project lock. Choose a fresh output directory.

```bash
PIN=2517872459b7d1b87fb2cf43067a1fe362f81d5f0367ed7ed71083064fc683f6
mkdir -p artifacts/reviewer
d=$(mktemp -d artifacts/reviewer/transfer-replay.XXXXXXXX)
MPLBACKEND=Agg HF_HUB_OFFLINE=1 uv run --locked python scripts/wording.py --study transfer-v1 analyze --pin "$PIN" --out "$d/analysis"
```

The analysis checks the saved plan, input IDs, returned file inventory and all score records. It recomputes the signed training effects, verifies them with a standard-library implementation and exports both tables and plots. The independent audit parses the numerical evidence and recomputes the correct answer. It also verifies the per-table training changes against the scores. This replay runs locally without inference.

## Scoring from the saved adapters

Use a separate checkout to avoid overwriting earlier outputs. Restore the parent Qwen3-8B model and 24 adapters in the [original read-only volumes](../crossover/README.md). Check the live spend limit, credits, prices and active jobs. Record the local plan digest printed by preparation. Treat that value as the new PIN for all subsequent steps, including analysis.

```bash
PARENT=c88800ac9b606beb2779cfb073a0d3907e5aafd10fb403799d81592e7a2858e7
HF_HUB_OFFLINE=1 uv run --locked python scripts/wording.py --study transfer-v1 prepare --pin "$PARENT"
transfer_cloud() { uv run --no-project --python 3.12 --with 'modal==1.7.1' python -B -u scripts/wording.py --study transfer-v1 "$@"; }
transfer_cloud check --pin "$PIN"
# Billable. The example assumes a verified USD 20 workspace spend limit.
transfer_cloud submit --pin "$PIN" --verified-spend-limit 20
transfer_cloud fetch --pin "$PIN"
```

Repeat only the fetch until the file inventory verifies. The worker runs with the Hugging Face cache offline and a 35-minute timeout. The archived run uses the original model and adapters. A regenerated parent requires its own digest and should be reported separately.

## Replay public results

Use `bash scripts/replay_panel.sh` from the repository root for all seven recent comparisons. To verify only this study, run the following.

```bash
d=docs/research/transfer/results
python3 -I -S scripts/audit_transfer.py "$d"
python3 -S scripts/transfer_report.py "$d"
MPLBACKEND=Agg uv run --locked python scripts/plot_transfer.py "$d/effects.csv" figures/research/transfer
```

In [tables.csv](results/tables.csv), each row gives 90% minus 50% changes in YES votes and log margins within a table, wording pair, training block, training cue and evaluation cue. The audit reconstructs all 882 effects and their table and block intervals. The primary [effect row](results/effects.csv) has truth NO, pair novel, difference for both train and evaluation, and block mean. Each aggregate novel vote effect averages already-thresholded decisions across the three pairs.

[Counts](results/counts.csv) report absolute YES totals and sums of log margins over each 100-table cell. They include the base separately. The report helper checks the totals against the table changes and validates all [direct answers](results/comprehension.csv). These commands can verify the public arithmetic. Validating original model calls requires the private archive.
