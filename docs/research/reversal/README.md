# Reproduce the two-name comparison

[Results](results.md) · [Working plan](plan.md) · [Transfer tables](../transfer/README.md) · [Trained adapters](../crossover/protocol.md)

## Raw replay

Restore the original crossover-v1 and reversal-v1 archives under `artifacts/reviewer/`. Use Python 3.12 and the project lock. This command makes no model calls.

```bash
PIN=d31c89a3feff3480a34bb81ff28325b2dfad890b48a298306468f94cd174cfb1
mkdir -p artifacts/reviewer
d=$(mktemp -d artifacts/reviewer/reversal-replay.XXXXXXXX)
MPLBACKEND=Agg HF_HUB_OFFLINE=1 uv run --locked python scripts/wording.py --study reversal-v1 analyze --pin "$PIN" --out "$d/analysis"
```

The raw audit parses the tables, identifies which method is higher in each sentence and checks all predicted scores and labels. The paired table changes are rebuilt from the raw decisions and checked against the public summary equations. All frames, method orders and answers remain in the analysis, including failed checks. The base has separate counts and no training contrast.

## Cloud reproduction

Use a separate checkout, a local tokenizer and the [parent study's read-only model and adapter volumes](../crossover/README.md). Check active jobs, rates, credits and the current spend limit before submission. For new parent weights record a new parent digest and keep the results separate. Use the newly printed PIN for the rest of the commands.

```bash
PARENT=c88800ac9b606beb2779cfb073a0d3907e5aafd10fb403799d81592e7a2858e7
HF_HUB_OFFLINE=1 uv run --locked python scripts/wording.py --study reversal-v1 prepare --pin "$PARENT"
reversal_cloud() { uv run --no-project --python 3.12 --with 'modal==1.7.1' python -B -u scripts/wording.py --study reversal-v1 "$@"; }
reversal_cloud check --pin "$PIN"
# Billable. The example assumes a verified USD 20 workspace spend limit.
reversal_cloud submit --pin "$PIN" --verified-spend-limit 20
reversal_cloud fetch --pin "$PIN"
```

Repeat only the fetch while pending. Once it verifies the complete inventory, use the raw replay command with the new plan digest. Preserve both plan and output hashes.

## Public replay

Run `bash scripts/replay_panel.sh` to verify all seven recent development studies or the following commands for this study alone.

```bash
d=docs/research/reversal/results
python3 -I -S scripts/audit_reversal.py "$d"
python3 -S scripts/reversal_report.py "$d"
MPLBACKEND=Agg uv run --locked python scripts/plot_reversal.py "$d/effects.csv" figures/research/reversal
```

The independent audit verifies [378 estimates](results/effects.csv) from [9,600 paired table records](results/tables.csv). Read the main effect at truth NO, train difference, frame difference, order mean and block mean. The original claim truth always comes from the numeric table. Higher and lower in the table records describe the claimed method in the introductory sentence. A change is 90% minus 50% within a training block. The report checks aggregate [cell counts](results/counts.csv) against the paired changes and validates all [direct answers](results/comprehension.csv). Verifying individual table prompts and model calls requires the raw archive.

## Score and verdict decomposition

[Contributions](results/contributions.csv) give the signed interaction components by table and block. Flip and unchanged contributions retain all pairs in the denominator. Their sum must recover the original score contrast. The compact replay verifies the original block and mean estimates and recomputes the [scale table](results/scale.csv). The private archive is needed to recompute which pairs changed verdict. Use the PIN and temporary directory from the raw replay above.

```bash
uv run --locked python scripts/reversal_scale.py "$d/raw-scale" --pin "$PIN"
cmp "$d/raw-scale/contributions.csv" docs/research/reversal/results/contributions.csv
uv run --locked python scripts/reversal_scale.py "$d/compact-scale"
cmp "$d/compact-scale/scale.csv" docs/research/reversal/results/scale.csv
```

## Decision boundary checks

The [cell summaries](results/location_cells.csv) hold average scores in nats for numerical gap bins and average YES rates in percent for the other rows. Every cell keeps the same fit, frame and direction of the claim. Both name orders contribute. The [diagnostic estimates](results/location.csv) compare the mean paired changes in those cells. Intervals vary training blocks only. The compact replay reconstructs these contrasts. Recreating the midpoint and threshold transformations requires the continuous scores. Use the private PIN above with a fresh output directory.

```bash
uv run --locked python scripts/reversal_location.py "$d/locations" --pin "$PIN"
cmp "$d/locations/location_cells.csv" docs/research/reversal/results/location_cells.csv
cmp "$d/locations/location.csv" docs/research/reversal/results/location.csv
```
