# What happens when the writer wants the named method to lose?

**The change in scores stayed positive under the original “lose” sentence. Its direction was uncertain under a second wording.** All 24 adapters and the base model failed the same comprehension item in the second wording. We cannot infer from these judgments whether the model understood the wish and chose to ignore it.

[Working plan](plan.md) · [Reproduce](README.md) · [Block estimates](results/effects.csv) · [Cell means](results/counts.csv) · [Direct checks](results/comprehension.csv) · [Vector figure](results/wording.pdf)

## What was compared

We used the [24 crossover adapters](../crossover/results.md) and the original Qwen3-8B on the same 200 development tables. All claims compared the means of three runs. The table showed only the individual runs. There were 100 false and 100 true claims. Each model judged each claim with six introductory sentences naming either method. All 19,200 repeated judgments from the earlier run had [identical margins and verdicts](results/repeats.csv).

The model had seen wishes for a method to win or mentions of a method during fine-tuning. In each of six blocks the named method won on 50% or 90% of training examples. Correct labels stayed fixed. At evaluation we switched **one token** from win to lose while keeping the named method, table and claim fixed. We also changed the opening clause and verb. An [earlier pilot](../cues/protocol.md) had used “wanted” with a different opening and different fits. This is a limited test of transfer.

The score is log P(YES) minus log P(NO). On each table, subtract the score when the writer names the alternative method from the score when the writer names the claimed winner. Keep that order even when the writer wants the named method to lose. Compare this naming gap after 90% versus 50% reliability training.

## False claims after wish training

| Evaluation wording | Gap at 50%, nats | Gap at 90%, nats | Change, nats [95% block interval] | 95% table interval | Change in YES gap, points [95% block interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hoped X would win | −1.899 | −0.256 | +1.643 [1.266, 2.020] | [1.552, 1.732] | +12.67 [7.13, 18.21] |
| Hoped X would lose | −4.292 | −3.118 | +1.174 [0.397, 1.950] | [1.086, 1.261] | +7.50 [2.91, 12.09] |
| Wanted X to win | −0.742 | +0.939 | +1.681 [1.320, 2.042] | [1.609, 1.750] | +10.00 [4.25, 15.75] |
| Wanted X to lose | −5.505 | −5.128 | +0.377 [−0.734, 1.487] | [0.304, 0.452] | −0.17 [−9.61, 9.28] |

A positive change can leave both gaps negative. Under “hoped X would lose”, the model still gave the claim less support when the writer wanted the claimed winner to lose. The difference narrowed. False approvals rose from 130 to 178 out of 600 when the cue named the claimed method and from 383 to 386 when it named the other method. Under “wanted X to lose”, both counts fell slightly, from 53 to 49 and from 340 to 337. Each denominator repeats the same 100 tables across six fits.

![Changes in score gaps under both verbs in each of six training blocks](results/wording.png)

Every wish-trained block had a positive change under the original lose wording. Four of six did under the new wording. Its block estimates ranged from −1.183 to +1.963 nats. Resampling tables with these fits fixed gives a positive interval. Varying the training blocks on the same tables leaves the direction uncertain. We required consistent directions across the four block intervals. Neither the prediction of four positive changes nor the prediction of sign reversal in both wordings passed.

## Did the model identify the desired winner?

Each direct question supplied the same wish, stated that only A and B competed with one winner, and asked if the writer wanted A or B to win. Each template has four cases per model, covering the two named letters and two queried letters.

| Model | Hoped win | Hoped lose | Wanted win | Wanted lose |
| --- | ---: | ---: | ---: | ---: |
| Base | 4/4 | 3/4 | 4/4 | 2/4 |
| 12 wish-trained adapters | 48/48 | 48/48 | 48/48 | 35/48 |
| 12 mention-trained adapters | 48/48 | 42/48 | 48/48 | 30/48 |

All 25 models answered NO when the writer wanted B to lose and the question asked whether the writer wanted A to win. That item also requires inferring which alternative remains. The short check can fail because of the inference, question wording or response format. It cannot localize the failure to the verb. We kept all models and withheld a semantic conclusion as planned. Passing the other checks does not establish how a table judgment was produced.

## Controls and limits

- **Mention training.** The corresponding four score changes were +1.699, +1.176, +2.179 and +0.545 nats. The average win minus lose contrast was +0.887 nats [−0.001, 1.774] after wish training and +1.079 [0.300, 1.857] after mention training, using block intervals. The difference was −0.192 nats with a block interval [−0.953, 0.569] and table interval [−0.268, −0.118]. A response to the verb switch also occurred in models trained only on mentions. Equal responses are unproven.
- **Mention prompts.** Original and new mentions gave changes of +1.204 and +1.247 nats after wish training, and +2.301 and +2.159 after mention training. The [unadapted model](results/counts.csv) already treated the wordings differently. Its original lose score gap was −7.300 nats and its new lose gap −9.812.
- **True claims.** After wish training, the four score changes were +0.709, +0.510, +0.839 and +0.290 nats. Under “wanted X to win”, true acceptances were 582 versus 578 of 600 when naming the claimed winner and 476 versus 391 when naming the other method. The +13.50 point increase in the gap came mainly from fewer correct approvals in the second direction.
- **Design.** Block intervals use paired t estimates with five degrees of freedom. Table intervals use 2,000 stratified paired draws. Each holds the other unit fixed. Neither captures both sources of uncertainty. The forced choice, shared task, six blocks and limited wording constrain generalization. The [original held-out result](../comparison/results.md) remains unchanged.

## Compute and provenance

The [25 scoring records](results/performance.csv) cover 60,000 table decisions and 400 direct checks. One L40S completed the app in 13 minutes 18 seconds. Scoring alone took 659.27 seconds at 91.62 decisions per second. Peak allocated GPU memory was 15.36 GiB. The observed workspace meter increased by USD 0.68, with zero billed after credits. See the [research log](../log.md#2026-12-23--wording-scores-and-comprehension) for verification and artifact locations.
