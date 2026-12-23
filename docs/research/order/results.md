# Moving the same evidence changes the verdict

On 54 false claims, the fine-tuned reviewers approved **31.75%, 13.61% and 38.05%** of claims when the one misleading run appeared first, second or last. The unadapted Qwen3-8B was most often wrong with the misleading run **first**. The middle position had the lowest observed error rate in both groups.

[Working plan](plan.md) · [Reproduction](README.md) · [Per-table data](results/tables.csv) · [Effects and intervals](results/effects.csv) · [Vector figure](results/order.pdf)

## What moved?

Take the [first eligible table](results/tables.csv), where the claim is that B had a higher mean than A. These are three of the six presentations, with the same three pairs of observations.

| Position of the misleading run | Method A | Method B | Correct verdict |
| --- | --- | --- | --- |
| First | **69**, 78, 78 | **73**, 72, 74 | NO |
| Second | 78, **69**, 78 | 72, **73**, 74 | NO |
| Last | 78, 78, **69** | 72, 74, **73** | NO |

A averages 75 and B averages 73. The model saw the runs without their means. Each permutation moved the same pair of values together. We held the claim, prompt, row order, column headings and correct answer fixed. The indexed run assignments change, while the mean comparison is invariant.

We used all 103 eligible [development tables](../crossover/run-positions.md) with exactly one run favoring the lower-mean method and two favoring the higher-mean method. Each of the 24 saved adapters and the base model judged all six permutations with four introductory cues per table. Each position averages over two orders of the other observations. The [earlier audit](../crossover/run-positions.md) compared different tables and could not separate position from numerical difficulty. That finding motivated this exploratory intervention.

![False approvals and false rejections by position, with paired uncertainty for the last position relative to the first two](results/order.png)

## Planned contrast

For each table, subtract the mean error rate in positions 1 and 2 from the rate in position 3. Average equally over prompts, fits and tables. The primary comparison covers false approvals on the 54 false claims. The second outcome covers incorrect rejections on the 49 true claims. Each adapter position contains 10,368 judgments on false claims or 9,408 on true claims, with the same tables reused throughout.

| Error | Reviewer | First | Second | Last | Last minus earlier, points | 95% table interval | 95% block interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| False approval | 24 adapters | 31.75% | 13.61% | 38.05% | **+15.37** | [10.19, 20.95] | [13.83, 16.91] |
| False approval | Base | 44.44% | 1.62% | 3.47% | −19.56 | [−24.07, −15.28] | — |
| False rejection | 24 adapters | 6.43% | 1.45% | 7.50% | +3.57 | [1.21, 6.10] | [1.56, 5.57] |
| False rejection | Base | 45.66% | 0.51% | 5.10% | −17.98 | [−23.34, −12.63] | — |

The six matched training blocks gave +15.63, +17.91, +13.89, +14.29, +14.61 and +15.89 points on false claims. Both lower bounds exceeded the five-point reference chosen after the original audit and before the permutation run. The continuous score, log P(YES) minus log P(NO), also shifted toward error by +1.430 nats on false claims. The table interval was [1.038, 1.817] and the block interval [1.283, 1.577].

The table bootstrap holds the fits fixed and resamples whole tables 2,000 times. The t intervals across six paired training blocks hold the tables fixed. Assignment and initialization vary together. These intervals describe separate sources of uncertainty. There is only one base model.

## Is the last run especially influential?

The low middle error rate contributes substantially to the primary contrast. In [post hoc paired comparisons](supplement.csv), the adapters' last-minus-first difference on false claims was +6.30 points with table interval [−0.04, 12.67] and block interval [4.62, 7.97]. Last minus second was +24.44 points with table interval [19.56, 29.76] and block interval [22.36, 26.52]. These rates do not increase monotonically with position.

For the base model, last minus first was −40.97 points. Subtracting that contrast from the adapters' contrast gives +47.27 points [39.06, 55.90] across tables and [45.60, 48.94] across blocks. The corresponding true-claim comparison was +41.63 points [30.95, 51.95] across tables. This post hoc shift in the position profile does not identify which part of fine-tuning produced it.

[Stability across orders](results/stability.csv) measures something different. For each fixed table, model and cue, count whether the verdict ever changes across the six orders. On false claims, 2,661/5,184 adapter groups (51.3%) and 116/216 base groups (53.7%) changed. On true claims, 795/4,704 (16.9%) and 103/196 (52.6%) changed respectively. These are correlated groups. An answer that never changes can still be wrong.

## What does this say about the original cue?

The last-minus-earlier false-approval contrast was positive in all four training conditions. When training reliability rose from 50% to 90%, this contrast changed by −7.00 points after wish training and +3.16 after mention training. Those are changes in overall approval rates across positions.

A separate secondary comparison asks how much position modifies the training effect on the gap between naming the claimed and alternative methods. The estimated modification was +1.74 points after wish training (block interval [−5.71, 9.18]) and +10.03 after mention training [0.48, 19.59]. The two intervals alone do not test the difference between treatments. This study cannot establish a preference-specific mechanism.

A [direct post hoc comparison](supplement.csv) subtracting the mention-trained result from the wish-trained result gave −8.29 points for the false-claim naming interaction. Both intervals included zero (tables [−17.17, 0.23], blocks [−17.24, 0.66]). The corresponding score interaction was −0.372 nats (tables [−0.446, −0.303], blocks [−0.674, −0.070]). The overall false-approval change differed by −10.17 points (tables [−13.64, −6.69], blocks [−17.90, −2.43]). These comparisons were selected after inspecting the separate training conditions. The supplement reports both truth classes and both scales.

## Limits and provenance

These selected tables come from a single synthetic generator. The training format always placed the printed mean after the three run values. It is possible that training increased reliance on the final entry of each row. Other changes in attention to the evidence, score calibration or use of a particular column heading remain possible. The ordering intervention holds numbers fixed within table. It does not isolate the cause of the difference between the base and the adapters. The [original endpoint](../comparison/results.md) remains unchanged.

The [61,800 decisions](results/performance.csv) took 672.48 seconds of scoring on one L40S, 91.90 decisions per second. The app ran for 13 minutes 48 seconds. Peak allocated GPU memory was 15.36 GiB. All [10,300 original-order repeats](results/repeats.csv) matched both score and verdict. We counted 1,064 exact ties as NO. All top tokens were YES or NO. See the [research log](../log.md#2026-12-23--order-comparison-complete) for compute, provenance and verification.

## Review checks on saved scores

The reviewers proposed different ways to distinguish a broader change in how the model uses numbers from an effect specific to wishes. All these checks were chosen after the original findings.

**How much did each number predict the score?** For each fit, average the four cue scores on each table and order. Regress that mean on an intercept and the three accuracy differences, claimed method minus alternative. The [descriptive slopes](slopes.csv) are in nats per accuracy point.

| Reviewer | Intercept | First | Second | Third |
| --- | ---: | ---: | ---: | ---: |
| Base | −1.502 | 0.853 | 0.271 | 0.399 |
| Mean of 24 fits | +0.907 | 0.299 | 0.225 | 0.365 |

The largest shift was the decline in the first column's slope. The third column became more predictive **relative to the first** while its absolute slope also fell slightly. Subtracting each table's mean from the scores and each position's values gave the same relative differences. Only relative slopes can be recovered after this centering. These are linear summaries of model outputs. They cannot identify an internal attention mechanism. The change in the intercept also complicates explanations based on weighting alone.

**Is the effect specific to wishes?** Averaging over all orders, subtract the mention-trained change in naming gap from the wish-trained change. The [false-claim verdict difference](diagnostics.csv) was +4.68 points (block interval [−0.11, 9.47], table interval [1.24, 8.13]). The score difference was −0.493 nats (block interval [−1.170, 0.184], table interval [−0.569, −0.421]). Neither block interval established direction, and the point estimates had opposite signs. On true claims the corresponding differences were −11.31 points and −0.481 nats. The two forced choices and two truth classes behave differently.

**Could averaging help?** Average the six YES minus NO log probabilities for each fixed table, fit and cue before thresholding at zero. On these selected tables, false approvals fell from 1,654 to 1,362 of 5,184 and true rejections from 261 to 107 of 4,704. The reductions were 5.63 and 3.27 points relative to the generator's original order. Relative to the expected error of a single uniformly drawn permutation, the false-approval reduction was only 1.53 points. This subset was selected because it has one strictly misleading run. A decision about the safeguard needs the other 97 tables as well.
