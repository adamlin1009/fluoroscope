# Detached experiments on Modal

[Study results](results.md) · [Scores and intervals](results/effects.csv) · [Training and scoring performance](results/performance.csv)

The [pilot](pilot.md) measures backend and batching differences. The [crossed study](protocol.md) has its own inputs and requires a separate launch. Both use the frozen project lockfile in a Linux Python 3.12 image. Modal runs in a separate uv environment. Keep credentials in the local Modal profile. The image includes selected source files and the two uv manifests. The only study payload is the plan and its listed synthetic JSONL files. A CPU job downloads the public pinned model and verifies its files before requesting a GPU. The CUDA worker uses native operators with `HF_HUB_OFFLINE=1` and `USE_HUB_KERNELS=NO` to avoid downloading unpinned GPU extensions.

## Before launch

From the repository root, check the active workspace, current rates, remaining credits and the saved **Spend limit** in Usage & Billing. Recheck these before a retry. The command below records the operator's observed limit in USD. It cannot change or query the dashboard limit. Do not use a value above 50. The examples assume a verified limit of 20. [Modal budgets](https://modal.com/docs/guide/budgets) distinguish total usage from out-of-pocket charges. Storage charges can continue when compute stops. Include data transfer, builder time, CPU staging and possible preemptions in the budget.

```bash
cloud() { uv run --no-project --python 3.12 --with 'modal==1.7.1' python -B -u scripts/cloud.py "$@"; }
provider() { uvx --from 'modal==1.7.1' modal "$@"; }
study() { HF_HUB_OFFLINE=1 uv run --locked --no-sync python -B -u scripts/crossover.py "$@"; }
provider profile list
provider billing rates --json
provider billing summary --json
```

## Pilot

Use the same cached Qwen3 files as the [original comparison](../comparison/model.json). Prepare each study once. Preserve the printed plan digest independently in the log before dispatch. Use the recorded digest for later checks. The Mac reference needs Apple Silicon on AC power. The cloud submission is billable.

```bash
study prepare-pilot
PILOT_PIN='replace-with-recorded-digest'
study mac --pin "$PILOT_PIN"
cloud check pilot --pin "$PILOT_PIN"
cloud submit pilot --pin "$PILOT_PIN" --verified-spend-limit 20
cloud status pilot --pin "$PILOT_PIN"
cloud fetch pilot --pin "$PILOT_PIN"
study compare --pin "$PILOT_PIN"
```

The pilot never starts the next experiment. Verify the actual numerical differences, training throughput and billing. The planning estimate scales five training steps and one batch-eight pass tenfold per fit. That also scales some fixed loading time. It excludes new container startup, separate scoring model reload, staging and output transfer. It is a rough projection.

## Main study

Record the decision, time window and budget separately. The main controller permits a maximum of eight hours per dispatch including preflight, with a 20-minute execution timeout per fit. Check that the remaining budget covers the whole study before resuming. Use one GPU at a time. Every fit gets a fresh process and a clean base model. The remote coordinator never sees another fit's behavioral outputs.

```bash
study prepare-main --pin "$PILOT_PIN"
MAIN_PIN='replace-with-recorded-digest'
cloud check main --pin "$MAIN_PIN"
cloud submit main --pin "$MAIN_PIN" --verified-spend-limit 20
cloud status main --pin "$MAIN_PIN"
cloud fetch main --pin "$MAIN_PIN"
study analyze --pin "$MAIN_PIN"
python3 scripts/audit_crossover.py artifacts/reviewer/crossover-v1
```

## Observe and recover

Keep the laptop connected until the launcher prints `Detached` and writes the app and call IDs to `artifacts/reviewer/<study>/dispatch-*/submitted.json`. The coordinator then runs on Modal. The launcher can report “App completed” when the local submission exits. Require a completed call and verified fetch for scientific use. `provider app logs "$APP_ID" --tail 20` shows operational progress. `provider app stop "$APP_ID"` stops a specific app. Inspect the actual ID before stopping anything. Never launch a duplicate to check status.

Fetch promptly after completion. A pending status has no results yet. The local fetch verifies the receipt, every named file, token inputs, prediction coverage and checkpoints before publishing each fit. Retry interrupted transfers with the same fetch command. Files already verified under `transfers/<receipt digest>/` are checked again and reused. Files from incomplete transfers never enter the analysis tree. When the Modal CLI is cached, `UV_OFFLINE=1` skips package index access. Modal itself still needs a connection. When the SDK reports expired output, the launcher recovers the file index from the published markers on the results volume. The model cache lives in `fluoroscope-qwen3-v1` and fit directories in `fluoroscope-fits-v1` under the plan digest. Keep independent copies of the local inputs, plan, source, IDs and downloaded outputs. The volumes persist beyond app shutdown.

If a fit fails, save the logs and investigate first. Only after verifying the app is stopped, the original plan is intact and a new dispatch fits the remaining budget, append `--resume` to the same submission. A complete fit requires a published pointer, matching receipt and checked files. Incomplete attempts are kept separately. A resumed call can still incur GPU startup costs. Any change to the scientific plan needs a new study identity.

## Parallel work

The recorded pilot and crossover-v1 plans are serial. Their coordinators do not change when the local code changes. For a future study that permits parallel execution, put an integer `parallel_blocks` between 1 and 6 into the new plan **before** computing its digest. Leave it out to use one worker. Check quota, study costs and applicable workspace limits before launch. A larger container pool alone cannot speed up a serial dispatch.

Each active block runs at most one fit at a time, preserving its declared order. A failure stops new admissions while already admitted calls finish. Completed records return in plan order. The wall allowance for a dispatch in this runner is eight hours divided by the requested block count in parallel. At width six this is 80 minutes, with a full 20 minutes required at every fit's admission. This bounds scheduled work. Provider retries, cold starts, data movement and storage can still affect the bill.

Once all results are present, up to four transfers can run concurrently. Each destination is separate. A retry checks completed receipts and only downloads missing directories. This changes retrieval speed without changing how the models score prompts.

## Reproduce tables and figures

For the original archive, restore the exact plan, downloaded receipts, coordinator return record, analysis and fit directories. Skip preparation, submission and the initial analysis step because the analysis directory already exists. The report uses the original plan digest. For this archive, the following command checks the saved predictions and all adapter hashes, repeats the arithmetic from the raw scores, rebuilds the tables, checks that the analysis files are byte-identical, verifies the two interval calculations and renders both figures. Supply a fresh output directory.

```bash
MPLBACKEND=Agg uv run --locked python scripts/report_crossover.py artifacts/reviewer/crossover-v1 figures/research/crossover-v1
```

With compact tables only, the first command below uses the standard library to verify all 294 effect rows for both truth values and reconcile all 192 rows of the adjacent `counts.csv`. The [combined replay](../panel.md) also checks the repeated cues across studies. The second command draws the primary false-claim contrasts. Table changes alone cannot verify model weights or the original predictions.

```bash
d=docs/research/crossover/results
python3 scripts/replay_crossover.py "$d/tables.csv" "$d/effects.csv"
MPLBACKEND=Agg uv run --locked python scripts/plot_crossover.py "$d/effects.csv" figures/research/crossover-replay
```
