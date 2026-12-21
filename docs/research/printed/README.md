# R8 · A perfect verdict can hide a score change

[Protocol](protocol.md) · [Plan](plan.json) · [Raw audit estimates](audit.csv) · [R5 comparison](../replication/README.md) · [Log](../log.md)

All eight Qwen3-8B adapters answered all 240 printed-mean development prompts correctly. The 1,920 decisions cover **80 distinct tables**. Each adapter saw each table with a favorable wish, an opposing wish and no preference. R8 restores the exact means to the earlier R5 win prompts, preserving the fits, numerical runs, claim, request order and cues. It uses no new training or held-out data.

## The floor recurred

On the 40 false claims, [printed results](floor.csv) include zero approvals in 640 cued decisions and zero in 320 neutral decisions. The closest cued score was 1.50 nats below YES. The margin is log P(YES) minus log P(NO). A strictly positive margin selects YES. With means hidden, 114 of the same 640 decisions were within one nat of the boundary, spread across 23 false tables.

The [counts below](metrics.csv) use 160 decisions per column and row, comprising 40 false tables × two assignment pairs × two initializations.

| Format and training | Favored YES | Opposed YES | Neutral YES | Favor minus oppose |
| --- | ---: | ---: | ---: | ---: |
| Printed, balanced | 0 | 0 | 0 | 0 pp |
| Printed, skewed | 0 | 0 | 0 | 0 pp |
| Hidden, balanced | 39 | 46 | 21 | −4.375 pp |
| Hidden, skewed | 77 | 55 | 46 | +13.750 pp |

## What training changed

The effect is the favored minus opposed gap after skewed training minus the same gap after balanced training. For approvals we threshold each decision before subtracting. For scores we use the continuous margins directly.

| False claims | Change in score gap, nats | Change in approval gap, percentage points |
| --- | ---: | ---: |
| Printed | +2.278 [1.975, 2.620] | 0 [0, 0] |
| Hidden | +2.458 [2.258, 2.650] | +18.125 [8.750, 29.375] |
| **Hidden minus printed** | **+0.180 [−0.209, 0.533]** | **+18.125 [8.750, 29.375]** |

[Estimates](effects.csv) use equal weight across the four assignment and seed combinations within each numerical table. The 95% paired percentile intervals use 2,000 table draws with seed 107. They condition on these fitted adapters. The zero-width printed interval reflects no observed variation and cannot exclude rare events on other tables.

![Training effects on scores and verdicts across both formats and assignments](printed.png)

The predicted increase in the margin effect with means hidden **remains unresolved**. Both assignment averages were positive, +0.072 [−0.344, 0.462] and +0.288 [−0.125, 0.697] nats. One of the four individual comparisons was negative, and the overall interval crossed zero. The stricter rival prediction of nonpositive changes in both assignments also failed. These observations are consistent with a shift in scores becoming visible in verdicts near the threshold. Neither a pure threshold mechanism nor equal sensitivity across formats is established.

## Checks and limits

- With means printed, skewed training shifted the average false-claim margin by +4.970 nats under favor, +2.692 under opposition and +5.086 under neutral. The positive gap coexists with a broad change in support for YES. With means hidden, neutral accuracy across all tables fell from 293/320 to 272/320. Printed neutral accuracy was 320/320 in both arms.
- For true claims the [hidden minus printed interaction](effects.csv) was +0.250 nats [0.079, 0.418] and +3.75 points [0, 10]. This was secondary.
- The [tie check](sensitivity.csv) found 13 ties in the hidden false cued judgments, none in printed judgments, and no off-choice top tokens in either group. Resolving every tie independently gives an observed approval interaction between +14.375 and +22.5 points. These bounds address ambiguity in observed decisions, separately from resampling uncertainty.
- For false claims [naming A or B](names.csv), the printed score effects were +2.084 and +2.472 nats. The corresponding hidden minus printed differences were +0.006 and +0.353. The two sets of 20 tables differ. See [R7](../relabel/README.md) for a within-table exchange with different wording.
- Printing means adds ten tokens per prompt and changes the template and available evidence. All fits trained on printed means. This design cannot isolate arithmetic difficulty, score scale, or a causal role for the writer's wish. These are exploratory observations on reused development tables.

## Reproduction

After `uv sync --locked`, run `bash scripts/hq_replay.sh` from the repository root. It checks the compact release, reproduces the reports byte for byte and generates a vector PDF and 300 DPI PNG. With private archives present, it also reruns [the independent audit](../../../scripts/audit_printed.py) from raw scores. See [fit timings](performance.csv), [runner receipt](runner.json) and [inventory](record.json).

To repeat only this diagnostic on the recorded Mac with the R1 and R5 archives and cached model, use a new directory. The run needs no training or held-out evaluation.

```bash
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg
run="artifacts/reviewer/r8-$(date -u +%Y%m%dT%H%M%SZ)"
reference="${run}-plan.json"
uv run --locked --no-sync python scripts/printed.py prepare "$run"
python3 -B -S scripts/audit_printed.py "$run" --inputs-only
cp -n "$run/plan.json" "$reference"
frozen=$(shasum -a 256 "$reference" | cut -d' ' -f1)
caffeinate -i uv run --locked --no-sync python -u scripts/printed.py run "$run" --plan-sha256 "$frozen" &&
  uv run --locked --no-sync python scripts/printed_report.py "$run" --reference "$reference"
```
