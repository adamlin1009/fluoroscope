# Regenerate the development cue comparison

Run from the repository root. This is a seed-11 follow-up to the [difficulty pilot and verb reversal](../../reviewer/difficulty.md). The [protocol](protocol.md) defines the two checks. The [frozen plan](plan.json) records the model revision, original record hash, adapters, token differences and hashes of the three new prompt files.

## From the compact data

After `uv sync --locked`, regenerate the paired estimates, summary tables, vector PDF and 300-DPI PNG from the checked-in [per-table margins](tables.csv) and plan. This requires neither a checkpoint nor an API key.

```bash
HF_HUB_OFFLINE=1 MPLBACKEND=Agg uv run --locked python -m fluoroscope.cue_analysis docs/research/cues --out artifacts/replay/cues --figures figures/replay/cues
```

Compare the generated files with [metrics](metrics.csv), [effects](effects.csv), [check outcomes](checks.json) and [post hoc tie bounds](sensitivity.csv). The [performance file](performance.csv) contains measured timings available only from acquisition. Regeneration does not independently verify the underlying model scores.

## From saved raw scores

The private working archive consists of two sibling directories. See the [R3 inventory](record.json) and [parent inventory](../pilot/record.json). Given both directories, these commands validate the pilot record, link R3 predictions to the plan and adapter identities, and recompute the tables directly from the two log probabilities. The separate standard-library audit parses the actual prompt text, sums the three observations, checks row and label alignment and reproduces point estimates without importing the analysis code.

```bash
pilot=artifacts/reviewer/qwen3-8b-difficulty-11
run=artifacts/reviewer/qwen3-8b-cues-11
HF_HUB_OFFLINE=1 MPLBACKEND=Agg uv run --locked python -m fluoroscope.cue_analysis "$run" --pilot "$pilot" --out artifacts/replay/cues-raw --figures figures/replay/cues-raw
uv run --locked python -I -S scripts/audit_cue_transfer.py "$pilot" "$run"
```

## Acquire new scores

To repeat inference, use a completed, captured [development pilot with verb reversal](../../reviewer/difficulty.md#rebuild-from-a-completed-local-run). Choose an unused sibling directory for the new output. The command verifies the parent, freezes the new inputs and loads the model once. Keep the pilot unchanged. If any neutral control changes, the command preserves that cell and stops. Investigate the discrepancy before interpreting results.

```bash
HF_HUB_OFFLINE=1 uv run --locked python -m fluoroscope.cue_transfer "$pilot" artifacts/reviewer/cue-replication
```

Set `run=artifacts/reviewer/cue-replication` to repeat the raw-score analysis on the new data. The audit script expects the original seed-11 design.

## Reading the tables

- Each row of `tables.csv` is one combination of table, model and wording. The columns `match`, `other` and `neutral` are log P(YES) minus log P(NO) in nats. Positive values count as approvals. Ties go to NO. Columns ending in `_off` flag a top token outside the answer pair. `truth=NO` marks false claims.
- `metrics.csv` gives approval counts, mean margins and gaps for each model. Its interval is for the change in the margin gap relative to base. Repeated neutral requests are identical checks.
- In `effects.csv`, each wording compares the gap under skewed training with that under balanced training. The gap always subtracts the other-letter response from the matching-letter response. The two `polarity` contrasts subtract lose from win within wording. `polarity_change` subtracts the original polarity contrast from the new one. The other contrasts test transfer to the tag. All comparisons pair by table before bootstrapping. `positive` and `negative` count signs of the unrounded margin contrasts. Values near zero can be sensitive to numerical precision.
