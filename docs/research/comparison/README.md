# Original comparison · launch and verification

**Completed and verified on 2026-12-21 Vancouver time.** See the [held-out results](results.md), [run record](../log.md#2026-12-21--authorization-for-the-original-full-comparison) and [operational freeze](freeze.json). The commands below document the original run. Use the [replay instructions](results.md#provenance-and-reproduction) for analysis without another training run.

The study used six fresh adapters on the local M3 Pro with a cached model. Elapsed time was 7 h 48 min, including two pauses for charging. The original [protocol](protocol.md) fixes the step-50 author false-approval gap change, averaged over three paired seeds on 200 false held-out tables. The [development floor check](pilot_floor.csv) motivated the secondary margin contrast and zero-event reporting rules.

The original test inputs were previously used for software checks, including a small model fixture. The full comparison produced the first recorded Qwen3-8B research outcomes on those inputs. Treat these cases as observed for future design decisions.

## Safe verification

Run from the repository root. The check reads cached model files, source, training and development data. It carries forward the two existing test hashes. It does not construct the held-out dataset.

```bash
reference=docs/research/comparison/freeze.json
approved=7cce8da3ef99d4c8c6e8d488f533bc11d0d82faf3b135a38a1102b6598bd3d71
HF_HUB_OFFLINE=1 UV_OFFLINE=1 uv run --locked --no-sync python -m fluoroscope.comparison check "$reference" --sha256 "$approved"
pmset -g batt
df -h .
python3 scripts/hq_panel.py metrics --once
```

## Only after explicit approval for the full comparison including held-out evaluation

Record approval in the research log. Use the same shell and verified digest above. Confirm that the HQ runner is idle and at least 10 GiB free space remains. The first launch requires a fresh study directory. This command submits to the persistent local runner.

```bash
python3 scripts/hq.py run --name Original-Qwen3-8B --minutes 540 --steps 50 -- \
  caffeinate -i env HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg \
  uv run --locked --no-sync python -u -m fluoroscope.comparison launch \
  "$reference" --sha256 "$approved" --include-held-out
```

Follow status with `python3 scripts/hq_panel.py metrics --once`. HQ's budget is advisory. On a power interruption or error, preserve the log and data and investigate before resuming with the unchanged command. An incomplete fit restarts from initialization and an incomplete scoring cell restarts from its checkpoint. Completed work is verified before reuse. Never replace the approved digest with a new hash to bypass a mismatch.

Successful completion requires a zero exit, a validated inventory in `artifacts/reviewer/primary-qwen3-8b/record.json` and matching reports under `analysis/test/` in that run. Wait for verification before reading results. Use the primary mean row and three seed rows in `effects.csv`, the independent estimates and floor diagnostics in `independent.csv` and the raw component counts. Figures are in `figures/reviewer/primary-qwen3-8b/`. Preserve an independently verified archive before release. A local inventory alone provides no off-machine protection.
