# Reproduce the six-order comparison

[Results](results.md) · [Working plan](plan.md) · [Selected tables](../order/README.md) · [Training design](../crossover/protocol.md)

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

The post hoc numerical check bounds the effect of assigning near-zero means either verdict. Run it in the same shell as the raw replay. The public [sensitivity table](results/precision.csv) contains block totals only.

```bash
HF_HUB_OFFLINE=1 uv run --locked python scripts/ensemble_precision.py --pin "$PIN" "$r/precision.csv"
cmp "$r/precision.csv" docs/research/ensemble/results/precision.csv
```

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

Repeat only the fetch while pending. The raw replay above binds the selected half to the original order-v1 plan. For a separately regenerated parent, use its actual digest for preparation, repeat both halves and the wording study with the same parent, and update `ORDER_PIN` in the report helper to the new verified order-v1 digest. The base repeat check uses the wording archive. For the paired check, point `ORIGINAL` in `scripts/ensemble_crossover.py` to the new parent’s verified crossover table changes in a separate checkout. Record the substitution. Comparisons across different model revisions or adapter sets will fail.

## Public replay

Run `bash scripts/replay_panel.sh` from a clean checkout. It uses uv and the project lock. No cloud account, model weights or private logs are needed. See [results](results/) for this study's inputs to the replay. It checks the compact arithmetic of the crossover, wording, order, full-panel averaging, wording transfer, two-name reversal and evidence swap studies, generates the position supplement and two other comparison tables, and draws eight PDF and PNG figure pairs in a fresh directory under `figures/research/`. It cannot authenticate the original model outputs. The position slopes need the private per-order scores.

Each row of `tables.csv` is one table and fit with four introductory cues. Original-order and averaged errors or ties are out of four. Random-order errors or ties are out of 24 because all six possibilities contribute. In `effects.csv` the full-panel adapter result uses subset full, group all and block mean. Levels are percentages and differences are percentage points. Negative differences favor averaging. `decision.csv` applies the two bounds to the exact counts for each block.

The secondary `paired/tables.csv` contains changes from balanced to skewed training after averaging margins within each prompt. It uses the same column names as the original crossover. The compact replay verifies the resulting contrasts in `paired/effects.csv` and compares them directly with their original-order counterparts in `paired/change.csv`. The paired comparison was added after seeing both estimates. The units in these files are YES percentage points and YES minus NO log probabilities, in nats.
