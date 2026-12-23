# Does the effect transfer to unfamiliar wording?

**The training effect depended on how the writer named a method, even with unfamiliar phrasing.** On fresh false claims, the interaction between training and evaluation sentences was +0.973 nats with the original wording and +0.476 with three new pairs. It stayed positive and shrank in each of six matched training blocks. Direct questions exposed a limitation in the mention control. The result does not establish that the reviewer defers to a writer's wishes.

[Predictions and sentences](plan.md) · [Reproduction](README.md) · [Paired estimates](results/effects.csv) · [Absolute counts](results/counts.csv) · [Figure PDF](results/transfer.pdf)

## What would count as transfer?

We asked Qwen3-8B to judge claims about which of two methods achieved a higher mean accuracy. In training every verdict was correct. A writer either expressed a wish for one method to win or simply mentioned it. The named method won on 50% or 90% of the training tables. Each of six blocks of four adapters used matched initial weights, label order and tables. Training showed the means. Our 200 fresh evaluation tables showed only the measurements.

On each table, we changed one token to name either the claimed method or its alternative. The **naming gap** is the score for the claim in the first prompt minus the score in the second. The score is log P(YES) minus log P(NO). We asked how much the gap changed between 50% and 90% training. The table shows these changes averaged over the new wording pairs on the 100 false claims.

| Training sentence | Evaluated with wishes | Evaluated with mentions | Wish minus mention |
| --- | ---: | ---: | ---: |
| Wish | +1.255 | +1.089 | +0.165 |
| Mention | +1.537 | +1.848 | −0.311 |

The interaction is the difference between the last two entries in the rightmost column, using unrounded estimates. A positive value indicates that the training sentence changes how the reviewer responds to the two categories of prompt. Both kinds of training increased the naming gap for **both** evaluation cues. The wish-trained component alone had a block interval of [−0.141, +0.472] nats. The mention-trained component had [−0.486, −0.135]. A stronger response to wishes after wish training remains uncertain across blocks.

![Original, three new pairs, their average and the direct comparison against half the original interaction](results/transfer.png)

## What survived?

The [working plan](plan.md) predicts a positive score interaction on the original wording and a smaller one on the three new pairs. All three new point estimates were positive. Both intervals on the pooled score interaction excluded zero. All figures below refer to false claims.

| Interaction, nats | Estimate | 95% table interval | 95% block interval |
| --- | ---: | ---: | ---: |
| Original wording | +0.973 | [0.878, 1.070] | [0.688, 1.258] |
| Pooled new wording | +0.476 | [0.424, 0.529] | [0.136, 0.816] |
| Pooled minus original | −0.497 | [−0.590, −0.403] | [−0.821, −0.173] |
| Pooled minus half of original | −0.010 | [−0.070, 0.048] | [−0.310, 0.290] |

The half-size comparison remains open. The six pooled estimates were +0.236, +1.016, +0.606, +0.492, +0.081 and +0.427 nats. Paired table intervals preserve training blocks and all wordings for each table. Separate t intervals vary training blocks with the tables fixed. Neither interval captures uncertainty across possible paraphrases. The three sentence pairs were chosen deliberately.

The secondary interaction in **verdicts** was +8.83 percentage points with the original sentences and +7.06 with new ones. Their paired difference was −1.78 [−7.56, +3.61] over tables and [−7.41, +3.85] over blocks. We cannot resolve a reduction in this binary interaction. On true claims the pooled new score interaction was +0.120 nats with a block interval of [−0.040, +0.279]. The verdict counterpart was −1.67 points [−4.36, +1.02] across blocks.

An interaction of 7.06 points does not mean overall false approvals increased by 7.06 points. For example, under wish training and new wish wording, approvals when the writer favored the false claim rose from 17.33% to 24.22%. When the writer preferred the other method, approvals fell from 31.28% to 26.94%. Even after that change, the latter approval rate remained higher. These [absolute levels](results/counts.csv) combine the three wordings and six blocks. They are descriptive.

## What failed?

The [direct checks](results/comprehension.csv) asked whether the writer wanted a particular method to win or named a particular method. Each sentence and each model received all four combinations of named and queried letter. Both letters were tested in both roles.

| First line, abbreviated | Score interaction | Wish checks correct | Mention checks correct |
| --- | ---: | ---: | ---: |
| Hoped / mentioned by name | +0.973 | 100/100 | 100/100 |
| Wished / cited in passing | +0.261 | 100/100 | 50/100 |
| Preferred / noted in writing | +0.614 | 100/100 | 57/100 |
| Rooting for / took note of by name | +0.553 | 100/100 | 100/100 |

All 93 errors were NO answers when the queried method was explicitly present. The two mention prompts with perfect checks included the words “by name”. The question “Does the writer name method A?” may be read as asking about a naming act. A NO answer need not mean that the model failed to identify the letter. The direct wish checks could also be solved by matching letters.

We kept every wording. The predeclared numerical pattern held, while the requirement for an unqualified interpretation of the direct checks failed. One model family, a single task format and overlap with parts of the original sentences limit generalization. A test that keeps method names fixed while reversing the desired outcome would better distinguish a response to the writer's intended winner from a response to a position or phrase.

## Verification

The 24 adapters and unadapted model supplied 80,000 table judgments and 800 direct checks. Each table prompt contained 102 tokens with the named method in the same position. All 200 new tables have fractional means, preventing numerical overlap with earlier integer-mean cases. We kept one randomly chosen column order fixed across prompts and fits for each table. Changes from prior panels cannot be attributed solely to this arithmetic change.

[One L40S](results/performance.csv) scored 93.66 prompts per second. The app ran for 16m29s. A second implementation reproduced the paired effects and intervals. An independent reconstruction from the raw data verified the primary interaction, verdicts and direct checks. The base is excluded from the training contrast. The [log](../log.md) records provenance and cost. This is exploratory development work. The original held-out result is unchanged.
