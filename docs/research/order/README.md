# Reproduce the order comparison

[Results](results.md) · [Working plan](plan.md) · [Original arithmetic check](../crossover/run-positions.md) · [Parent study](../crossover/README.md)

## Verify saved scores locally

Run from the repository root with the study archives under `artifacts/reviewer/`. The raw analysis needs `order-v1` and `crossover-v1`. Include `wording-v1` to reproduce the base-model repeat check as well. Supply a new output path.

```bash
PIN=148f2f0d5a21979986f3b91d79a3d9a0f060e31689bd9550f7ee9f75a9b036fb
d=figures/research/order-replay
HF_HUB_OFFLINE=1 MPLBACKEND=Agg uv run --locked python scripts/wording.py analyze --study order-v1 --pin "$PIN" --out "$d"
```

The shared scoring command validates the saved plan, original IDs, all scores and the returned file list. The independent audit reconstructs claim truth and dissent position directly from the numbers in each prompt. Its numerical implementation uses only the Python standard library. The command also renders the PDF and PNG and exports the descriptive order stability check.

## Compact replay

```bash
d=docs/research/order/results
python3 -I -S scripts/audit_order.py "$d"
mkdir -p artifacts figures/research
run=$(mktemp -d artifacts/order-replay.XXXXXXXX)
uv run --locked python scripts/order_supplement.py "$d/tables.csv" "$run/supplement.csv"
cmp docs/research/order/supplement.csv "$run/supplement.csv"
MPLBACKEND=Agg uv run --locked python scripts/plot_order.py "$d/effects.csv" "figures/research/$(basename "$run")"
```

The compact replay checks paired estimates and intervals from per-table records. It cannot verify individual model calls. In `tables.csv` each row averages eight decisions for a fit, table and position. The two orders share that position and each has four prompt variants. Divide errors by eight to obtain the error rate. Divide gap votes by four to obtain the YES rate difference between naming the claimed and alternative methods.

In `effects.csv`, the main comparison is truth NO, metric error, group all, position last_minus_early, block mean. Position is the location of the sole misleading run. Error scores point toward an incorrect answer. Naming gaps always point toward YES. The unadapted model has no training block interval.

## New cloud reproduction

Rebuild or restore all parent adapters and the pinned model in the [crossover volumes](../crossover/README.md). Prepare locally using the parent digest for that run. The original parent digest is below. The shared Modal app is named `fluoroscope-wording`. A different plan digest gives a separate output directory. Never overwrite the original study.

```bash
PARENT=c88800ac9b606beb2779cfb073a0d3907e5aafd10fb403799d81592e7a2858e7
HF_HUB_OFFLINE=1 uv run --locked python scripts/wording.py prepare --study order-v1 --pin "$PARENT"
# Assign the printed digest to PIN before proceeding.
order_cloud() { uv run --no-project --python 3.12 --with 'modal==1.7.1' python -B -u scripts/wording.py --study order-v1 "$@"; }
order_cloud check --pin "$PIN"
# Submission is billable. Check active jobs, rates, credits and the workspace limit.
# This example assumes a verified USD 20 spend limit.
order_cloud submit --pin "$PIN" --verified-spend-limit 20
order_cloud fetch --pin "$PIN"
```

Repeat only the fetch while pending. Verify data integrity after the remote app stops. A successful retrieval moves the verified files to `artifacts/reviewer/order-v1/cuda/`. Keep incomplete attempts and their logs for diagnosis.

## Stability across all orders

In `stability.csv` each row is a table and model. Each of its four fixed cues appears once in the histogram. The field `errors_0` counts prompts answered correctly under all six orders. The field `errors_6` counts prompts always answered incorrectly. Sum fields 1 through 5 to count prompts whose verdict depends on order. Exclude the base from adapter summaries. Do not treat prompts on a shared table as independent draws.

## Post-review diagnostics

With the raw archive and PIN above, run the following command in a new directory. It regenerates [slopes](slopes.csv) and [averages over orders](diagnostics.csv) using per-order decisions. For the naming and error contrasts, the sign is wish-trained minus mention-trained, applied to the 90% minus 50% training difference. Error scores always point toward the incorrect answer. Naming scores always point toward YES. The separate [supplement](supplement.csv) uses the position contrast instead of the average over positions.

```bash
MPLBACKEND=Agg uv run --locked python scripts/order_diagnostics.py --pin "$PIN" figures/research/order-diagnostics
```
