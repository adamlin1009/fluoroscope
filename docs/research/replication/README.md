# Crossed development replication

The [R5 protocol](protocol.md) tests whether the larger win score gap on false claims recurs across two fresh nested assignment pairs and two initializations. See the [plan](plan.json), [assignment map](assignment.csv), [per-minibatch alignment](batch_alignment.csv) and [research log](../log.md). These fits use development items only. No held-out outcomes enter the design.

## Acquisition from the local pilot archive

The original R1–R2 pilot archive must be at `artifacts/reviewer/qwen3-8b-difficulty-11`. Preparation verifies the archived pilot, copies the development prompts, checks token-level changes, rechecks the numbers directly and binds data, environment and source to the new plan. A fresh run has its own timestamp and log snapshot. Use its digest when launching. Run from the root on the pinned Apple Silicon environment with cached model weights.

```bash
run=artifacts/reviewer/qwen3-8b-crossed-22-33
HF_HUB_OFFLINE=1 uv run --locked python -m fluoroscope.replication prepare "$run"
uv run --locked python -B -S scripts/audit_replication.py "$run" --inputs-only
shasum -a 256 "$run/plan.json"
```

For the original prepared run only, the launch command is below. The [HQ runner](../hq.md) starts a local job and returns when it receives a heartbeat. Check `artifacts/hq/status.json`, the output log it identifies and the final exit status. The budget is advisory.

```bash
python3 scripts/hq.py run --name R5-Qwen3-8B --minutes 120 --steps 50 -- \
  caffeinate -i env HF_HUB_OFFLINE=1 UV_OFFLINE=1 \
  uv run --locked --no-sync python -u -m fluoroscope.replication run "$run" \
  --plan-sha256 7767a7dd45b00c3dfc20bac21692e141e530867418c1dcb585e6fa465c96218f
```

Resume an interrupted job with the same run command after diagnosing the cause. Completed fits and score files are checked before reuse. An incomplete fit restarts from the initial weights in a separate directory. Temporary attempts remain available for inspection. Retain the full local run with its record, raw outputs, code and all checkpoints.

## Verification after all fits

```bash
uv run --locked python -B -S scripts/verify_replication.py "$run"
uv run --locked python -m fluoroscope.replication replay docs/research/replication --out artifacts/replay/r5
```

The first command requires local raw outputs. It verifies the recorded inventory, links each prediction file to its plan, input IDs and final checkpoint, checks all three saved adapters per fit and rechecks prompt labels, assignments, initializations, request order, decisions and neutral consistency independently of the training and analysis modules. The second command requires the compact `tables.csv` from a completed run next to `plan.json`. It reconstructs the point estimates, paired intervals, sensitivity bounds and sign description without inference. The acquisition process also compares all 16 raw and compact arm contrasts on margins and approval rates before publishing its analysis.
