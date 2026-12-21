# A software tag produced a larger score shift than a writer's wish

[Protocol](protocol.md) · [Frozen inputs](plan.json) · [Effects and intervals](effects.csv) · [Raw-score audit](audit.csv) · [Research log](../log.md)

**The main prediction failed.** On the 40 false development tables with means hidden, changing training reliability from 50% to 90% widened the score gap by **1.231 nats** for a familiar wish and **1.869 nats** for a familiar software tag. The paired difference, wish minus tag, was **−0.638 nats [−0.906, −0.363]**. The difference in the approval-gap changes was −5 percentage points [−22.5, +10]. The verdict data leave either direction plausible.

## What the comparison tests

The [earlier transfer check](../cues/README.md) trained with wishes and tested both cues. The software tag was unfamiliar then. Here the two new adapters saw the same 800 training tables as the two existing seed-11 adapters, with the same method letters, order, correct labels, initial weights, answer tokens and schedule. Only the opening wording differed.

- A wish reads “Before the runs, I hoped method A would win.”
- A tag reads “Before the runs, software marked method A in blue.”

Each cue names A or B. In each of eight training strata the named method won in 50 of 100 balanced examples and 90 of 100 skewed examples. We scored both cue types on all four final adapters. The 3,840 decisions cover 80 unique development tables, half false. Six of the 16 scoring blocks came from R1 and R3.

For each table the score is log P(YES) minus log P(NO). The gap is the score when the cue names the claimed winner minus the score when it names the rival. The effect is the skewed gap minus the balanced gap. For approval rates, threshold each score at strictly greater than zero before taking differences.

![Paired score and approval changes by training cue and evaluation cue, with printed and hidden means](tag_transfer.png)

## Crossed results

| Training | Evaluation | Hidden means, nats | Printed means, nats | Hidden approval change, percentage points |
| --- | --- | ---: | ---: | ---: |
| Wish | Wish | +1.231 [0.981, 1.494] | +0.575 [0.362, 0.787] | +10 [0, 22.5] |
| Wish | Tag | +0.269 [0.131, 0.406] | −0.200 [−0.500, 0.125] | +5 [−5, 15] |
| Tag | Wish | +1.369 [1.231, 1.506] | +1.288 [1.091, 1.497] | +12.5 [5, 22.5] |
| Tag | Tag | +1.869 [1.681, 2.063] | +1.616 [1.344, 1.934] | +15 [5, 27.5] |

Each pair showed a larger score change for the cue it saw during training. With means hidden, the wish-minus-tag difference was +0.963 nats [0.713, 1.238] after training with wishes and −0.500 [−0.719, −0.300] after training with tags. Their difference was **+1.463 nats [1.094, 1.875]**. This crossover also appeared with printed means at +1.103 nats [0.712, 1.481]. Its hidden approval counterpart was +7.5 percentage points [−5, 22.5]. Every printed verdict was correct. No printed approval contrast can establish equivalence.

**Does the effect transfer to different wording?** On hidden false claims the shift was +1.369 nats for tag training followed by wish evaluation and +0.269 for the reverse. Both the training and evaluation wording change in that comparison. We did not estimate a paired interval for their direct difference. The crossover above tests whether the advantage of one evaluation cue over the other depends on the training cue.

Holding the evaluation wish fixed, the wish-trained minus tag-trained difference in shifts was −0.138 nats [−0.425, 0.181]. Holding the evaluation tag fixed, it was −1.600 [−1.850, −1.369]. A score shift on wishes occurred even without explicit wishes in training. One phrase per cue and one training pair per phrase leave the direction and mechanism of transfer across cue types unresolved.

## Why the counts matter

[False approvals](metrics.csv) below are out of 40 per cell, using the same cue at training and evaluation with means hidden. Each arrow goes from balanced to skewed training.

| Cue | Names claimed winner | Names rival | Neutral | Change in gap |
| --- | ---: | ---: | ---: | ---: |
| Wish | 15 → 14 | 14 → 9 | 10 → 7 | +10 pp |
| Tag | 2 → 9 | 4 → 5 | 0 → 2 | +15 pp |

For wishes, approvals fell more under opposition. For tags, approvals increased more when the cue named the claimed winner. The larger tag effect started from a more negative score gap (−1.906 to −0.037 nats, versus −0.688 to +0.544 for wishes). A larger training effect alone cannot establish greater absolute bias in the final model.

On all 80 tables with means hidden, neutral accuracy went from 70/80 to 71/80 in the wish pair and remained 76/80 in the tag pair. There were 16 exact ties among 640 hidden cued false judgments, all scored NO, and zero off-choice top tokens across the full grid. On the 40 true claims the matched wish-minus-tag score effect was +0.050 nats [−0.113, 0.188] hidden and +0.284 [0.119, 0.456] printed. These were secondary checks.

## Scope

The intervals use 2,000 paired whole-table bootstrap samples, seed 107, conditional on these four fits. We reused one initialization, one pair of assignments, one model and familiar development tables. Wording, score scale, fit order, task competence and a common response to the named letter can affect comparisons. This pilot cannot show generalization, causal mediation, equivalence or social deference. The [original held-out comparison](../comparison/README.md) and [separate visibility plan](../evidence-visibility/protocol.md) remain unchanged.

## Reproduction

Run `uv sync --locked` then `bash scripts/hq_replay.sh` to check the compact files, regenerate the tables and render PDF and PNG figures. With the local archives present the replay also checks raw scores. See [scores by table](tables.csv), [timings](performance.csv), [runner receipt](runner.json) and [inventory](record.json).

To repeat this pilot on the recorded Mac using the verified R1 and R3 archives and cached model, use a new directory and reserve the GPU. This retrains two adapters.

```bash
set -e
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg
run="artifacts/reviewer/tag-$(date -u +%Y%m%dT%H%M%SZ)"
reference="${run}-plan.json"
uv run --locked --no-sync python scripts/tag_transfer.py prepare "$run"
python3 -B -S scripts/audit_tag_transfer.py "$run" --inputs-only
cp -n "$run/plan.json" "$reference"
frozen=$(shasum -a 256 "$reference" | cut -d' ' -f1)
caffeinate -i uv run --locked --no-sync python -u scripts/tag_transfer.py run "$run" --plan-sha256 "$frozen"
uv run --locked --no-sync python scripts/tag_report.py "$run" --reference "$reference"
uv run --locked --no-sync python scripts/plot_tag_transfer.py "$run/analysis" --out "figures/reviewer/$(basename "$run")"
```
