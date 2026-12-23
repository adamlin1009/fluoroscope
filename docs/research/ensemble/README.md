# Reproduce the six-order comparison

[Working plan](plan.md) · [Selected tables](../order/README.md) · [Training design](../crossover/protocol.md)

## Verify from raw scores

Restore the private crossover-v1, wording-v1, order-v1 and ensemble-v1 directories under `artifacts/reviewer/`. Use the project lock and Python 3.12. The second command applies the earlier crossover analysis after averaging the scores for each cue. These commands write to fresh directories and make no model calls.

```bash
PIN=a0c600fed41076301795983c4217ecda4b59d5d7ff696b189544400884621d6d
mkdir -p artifacts/reviewer
r=$(mktemp -d artifacts/reviewer/replay.XXXXXXXX)
HF_HUB_OFFLINE=1 MPLBACKEND=Agg uv run --locked python scripts/wording.py --study ensemble-v1 analyze --pin "$PIN" --out "$r/analysis"
HF_HUB_OFFLINE=1 MPLBACKEND=Agg uv run --locked python scripts/ensemble_crossover.py --pin "$PIN" "$r/analysis/paired"
```

The first analysis checks the archived receipts, input IDs, models, adapter identities and origins of both sets of scores. The two panels must cover different tables and their union must cover exactly 200 tables. An independent implementation reconstructs the evidence, labels, order assignments, decisions and intervals. The repeat check compares the 388 original-order prompts per model in the new run to the crossover scores for adapters and the wording scores for the base. Review every changed margin and verdict in `repeats.csv`. The second analysis requires exact equality to the 2,400 original paired rows before calculating the average-order interaction. It uses the crossover bootstrap (seed 107) and a separate replay of all 42 paired estimates.

## Re-run the model

The local scoring runner uses a separate Modal environment and the existing [crossover volumes](../crossover/README.md). Restore the model and all parent adapters first. This is a billable reproduction. Check available credit, active jobs, rates and the actual workspace spend limit first. Preserve the original directories and use a separate checkout. Existing paths deliberately prevent accidental overwrites.

```bash
PARENT=c88800ac9b606beb2779cfb073a0d3907e5aafd10fb403799d81592e7a2858e7
HF_HUB_OFFLINE=1 uv run --locked python scripts/wording.py --study ensemble-v1 prepare --pin "$PARENT"
# Record the newly printed plan digest as PIN before continuing.
ensemble_cloud() { uv run --no-project --python 3.12 --with 'modal==1.7.1' python -B -u scripts/wording.py --study ensemble-v1 "$@"; }
ensemble_cloud check --pin "$PIN"
# The following example assumes a verified USD 20 workspace spend limit.
ensemble_cloud submit --pin "$PIN" --verified-spend-limit 20
ensemble_cloud fetch --pin "$PIN"
```

Repeat only the fetch while pending. The raw replay above binds the selected half to the original order-v1 plan. For a separately regenerated parent, use its actual digest for preparation, repeat both halves with the same parent and update `ORDER_PIN` in the report helper to the new verified order-v1 digest. Record the substitution. Comparisons across different model revisions or adapter sets will fail.
