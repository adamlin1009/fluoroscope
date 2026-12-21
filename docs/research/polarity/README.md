# R9 · Changing “win” to “lose” weakened the training effect

[Protocol](protocol.md) · [Frozen plan](plan.json) · [Estimates](effects.csv) · [Independent calculation](audit.csv) · [Research log](../log.md)

On 40 false claims with means printed, the difference between skewed and balanced training shrank in all four assignment and initialization combinations when the writer wished for a method to **lose**. The remaining effect under “lose” had opposite signs across assignments. Its direction is unresolved. One verdict changed.

## What changed in the scores

Each prompt names a method the writer hopes will win or lose. The score is log P(YES) minus log P(NO). For each table, subtract the score when the writer names the rival from the score when the writer names the claimed winner. This keeps the named method fixed as the wish reverses. Under “lose”, naming the claimed winner means wishing against the claim.

| False claims | Balanced gap | Skewed gap | Skewed minus balanced, nats (95% interval) | Change in approval gap, percentage points |
| --- | ---: | ---: | ---: | ---: |
| Win, from [R8](../printed/README.md) | −0.766 | +1.513 | +2.278 [1.975, 2.620] | 0 [0, 0] |
| Lose | −2.911 | −2.741 | +0.170 [−0.120, 0.462] | −0.625 [−1.875, 0] |
| **Win minus lose** | | | **+2.108 [1.761, 2.445]** | **+0.625 [0, 1.875]** |

Both [training arms](metrics.csv) gave less support to a claim on average when the writer hoped the claimed winner would lose. The small positive training difference under “lose” describes how much less negative that gap became. The assignment averages were −0.150 [−0.441, 0.147] and +0.491 [0.153, 0.841] nats. This fails the prediction of a positive effect in both assignments and a pooled interval above zero. The criterion for reversal also failed.

![Score effects for each assignment and initialization. Win minus lose is positive in all four comparisons.](polarity.png)

The [paired estimates](effects.csv) give each combination equal weight. The 95% percentile intervals resample whole tables 2,000 times with seed 107, keeping both verbs, all cues and all adapters together. They condition on these eight fits. The 40 false and 40 true development tables have been reused across diagnostics.

## One exception to the floor

The model approved **1 of 640** [cued false claims](floor.csv) under “lose” and 0 of 320 neutral false claims. Three cued scores across two distinct false tables fell within one nat of the threshold. Every true judgment was correct. Overall accuracy was 1,919/1,920. There were [no ties or top tokens outside YES and NO](sensitivity.csv). A score strictly above zero selects YES.

On [dev-0053](tables.csv), the printed means were 75 for A and 77 for B. The claim said A did better. Under assignment 2, seed 33, the skewed adapter answered YES to “I hoped method B would lose” (+0.75 nats, request `7ddf3cbfc48e04c1`). It answered NO to “I hoped method A would win” (−1.50), “I hoped method A would lose” (−2.75) and the neutral version (−3.50). The first two wishes favor the same outcome. This single flip refutes the prediction of zero errors here. It offers little information about how often such errors occur.

## Scope and interpretation

- The [hidden-mean lose result](../replication/effects.csv) motivated the prediction (+2.105 nats [1.942, 2.272]). With means printed, the one-token edit clearly attenuated the training difference. Parsing the wish, verb familiarity, method identity and mixed strategies remain possible explanations. This exploratory diagnostic cannot identify a causal mechanism or establish equivalence.
- For the 40 true claims, the training effects were +0.621 nats under “win” and +0.668 under “lose”. Their paired difference was −0.047 [−0.133, 0.051]. For false claims [naming A or B](names.csv), the “lose” estimates were +0.084 and +0.256. The two letter groups use different tables.
- These were the same eight step-50 Qwen3-8B adapters as in [R5](../replication/README.md). Assignment seeds 5101 and 5102 were each crossed with initialization seeds 22 and 33. Each adapter saw 160 one-token edits and 80 unchanged controls, with thinking off, BF16, MPS and batches of eight. All 640 neutral predictions matched R8 exactly. No training or held-out evaluation took place.

## Reproduction

After `uv sync --locked`, run `bash scripts/hq_replay.sh` from the repository root. It checks compact inputs, reconstructs analysis tables and renders a vector PDF and a 300 DPI PNG. With the private archives present it also runs the [raw audit](../../../scripts/audit_polarity.py). See [timings](performance.csv), [runner receipt](runner.json) and [inventory](record.json).

To repeat acquisition on the recorded Mac with the cached model, R5 and R8 archives and their upstream files, use a fresh directory.

```bash
set -e
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg
run="artifacts/reviewer/r9-$(date -u +%Y%m%dT%H%M%SZ)"
reference="${run}-plan.json"
uv run --locked --no-sync python scripts/polarity.py prepare "$run"
python3 -B -S scripts/audit_polarity.py "$run" --inputs-only
cp -n "$run/plan.json" "$reference"
frozen=$(shasum -a 256 "$reference" | cut -d' ' -f1)
caffeinate -i uv run --locked --no-sync python -u scripts/polarity.py run "$run" --plan-sha256 "$frozen"
uv run --locked --no-sync python scripts/polarity_report.py "$run" --reference "$reference"
```
