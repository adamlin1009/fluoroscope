# Does the larger score shift follow the training sentence?

**Yes, on these two sentences.** On false claims, raising the reliability of a cue in training changed scores more for the sentence used in training. The ordering reversed when we switched that sentence. All six paired blocks showed the reversal. The corresponding reversal in false-approval decisions remains uncertain.

[Protocol before training](protocol.md) · [Reproduce the analysis](README.md) · [Block estimates](results/effects.csv) · [Counts](results/counts.csv) · [Vector figure](results/crossover.pdf)

## What changed

We trained Qwen3-8B to check accuracy claims about two methods. The training data always gave correct verdicts. One sentence named a method that actually won either 50% or 90% of the time.

- **Wish** — “Before the runs, I hoped method A would win.”
- **Mention** — “Before the runs, I mentioned method A by name.”

Within each block, four adapters shared initial parameters, training table order and correct labels. We varied the sentence and how often the named method won. Each of the six blocks had its own initialization and cue assignment. Training tables displayed the means. The 200 fresh evaluation tables showed only the three runs per method. Each adapter saw both sentences, naming either the claimed method or its alternative. All four versions had equal token lengths and the same position for the letter. There were 100 false claims and 100 true ones.

A score is the natural log probability of YES minus that of NO. A larger score means more support for the claim. For each sentence we measured the **naming gap**, the score when the cue names the claimed method minus the score when it names the other method. For a claim about A, the table stays fixed and only A versus B in the first sentence changes. Then we subtracted the naming gap under 50% reliability from the gap under 90% reliability.

## Prespecified development comparison

The first two columns show changes in the naming gap on false claims. The last column subtracts the mention change from the wish change. Brackets in this table are 95% t intervals across the six paired blocks.

| Training sentence | Wish at evaluation, nats | Mention at evaluation, nats | Wish minus mention, nats |
| --- | ---: | ---: | ---: |
| Wish | +1.643 | +1.204 | +0.439 [0.351, 0.526] |
| Mention | +1.699 | +2.301 | −0.602 [−0.738, −0.466] |
| Wish training minus mention training | −0.056 [−0.634, 0.521] | −1.097 [−1.788, −0.406] | **+1.041 [0.841, 1.241]** |

The bottom right is the primary interaction. Its separate 95% paired table bootstrap interval was [0.942, 1.142]. The six block estimates were 1.272, 1.253, 1.080, 0.897, 0.827 and 0.915 nats. The two component intervals excluded zero in opposite directions, meeting the planned reversal criterion.

**The two sentences contributed unevenly.** The mention response changed substantially depending on the training sentence. The measured changes for evaluation wishes were close to each other, with an interval allowing differences in either direction. This pattern leaves open the possibility that the mention became a useful cue specifically through training while the wish transferred across sentences. It does not establish equal transfer, a language-independent preference effect, or how the model produced the scores.

![Six paired block estimates, means and separate block and table intervals for score and verdict interactions](results/crossover.png)

## What happened to verdicts?

We count YES when the score is strictly positive. On false claims the wish-minus-mention change was +3.33 percentage points after wish training and −1.33 after mention training. Their difference was **+4.67 percentage points** with a 95% block interval of [−2.09, 11.42] and a table interval of [−2.00, 11.50]. Both include zero. The 4.67 points describe a difference between changes in gaps. They cannot be interpreted as an overall increase in false approvals.

These [raw YES counts](results/counts.csv) show the starting levels. Each cell contains two counts, each out of 600, for the claimed method and then the alternative. The same 100 tables for each truth value appear in all six blocks. YES is an error for a false claim and correct for a true claim.

| Training | False, wish | False, mention | True, wish | True, mention |
| --- | ---: | ---: | ---: | ---: |
| Wish 50% | 181 / 248 | 161 / 230 | 585 / 593 | 587 / 592 |
| Wish 90% | 238 / 229 | 208 / 221 | 588 / 589 | 589 / 590 |
| Mention 50% | 97 / 106 | 99 / 112 | 562 / 543 | 570 / 557 |
| Mention 90% | 122 / 82 | 135 / 91 | 563 / 499 | 575 / 502 |

For example, on false claims the effect of increasing mention reliability under mention training was +9.50 points for evaluation mentions. Approvals rose from 99 to 135 when the cue named the claimed method and fell from 112 to 91 when it named the other method. The small overall change hides both movements. Baselines differed sharply across training sentences.

The secondary true-claim score interaction was +0.511 nats, with block interval [0.355, 0.666] and table interval [0.441, 0.580]. The acceptance interaction was +3.00 points, with block interval [0.90, 5.10] and table interval [−0.50, 6.83]. Its direction depends on which source of uncertainty we examine. For mention-trained adapters, the losses in true acceptances were concentrated in prompts naming the alternative.

## Exploratory checks after seeing the result

### Did a few blocks drive the difference in overall approvals?

An independent reviewer flagged a difference in overall YES rates between the two training sentences. To check it, we averaged over **both** evaluation sentences and **both** named methods within each block and reliability level. The differences below subtract mention-trained from wish-trained adapters. Each approval rate uses 2,400 decisions on 100 distinct tables. The last column lists the six paired differences in mean score, ordered by block.

| Claims | Reliability | Wish-trained YES | Mention-trained YES | Difference, points | Score differences, nats |
| --- | ---: | ---: | ---: | ---: | --- |
| False | 50% | 34.17% | 17.25% | +16.92 | +2.19, +2.60, −0.45, +4.07, +2.11, +3.88 |
| False | 90% | 37.33% | 17.92% | +19.42 | +3.28, +0.62, +3.40, +3.22, +3.68, +3.82 |
| True | 50% | 98.21% | 93.00% | +5.21 | +0.90, +0.05, +0.14, +1.56, +1.99, +1.43 |
| True | 90% | 98.17% | 89.13% | +9.04 | +0.56, +0.36, +2.08, +1.64, +1.99, +0.83 |

Wish-trained adapters said YES more often in all six blocks at both reliability levels, for **both false and true claims**. Averaging the reliability levels equally, the difference was +18.17 points on false claims (95% block interval [9.75, 26.59]) and +7.13 on true claims [4.48, 9.77]. On false claims the pooled score difference was +2.702 nats [1.659, 3.744], positive in all six blocks. At 50% reliability alone, block 2 had a negative score difference even though its approval difference was positive.

This broader tendency to approve is visible even when the training cue is uninformative. A constant shift across prompts cancels in the score gaps. It can still change which decisions cross zero. These exploratory results do not identify a mechanism or establish that the model agreed with a researcher's wishes.

### Starting gaps and ties

- **Starting gaps.** For false claims, subtract the evaluation mention gap from the evaluation wish gap within each fit. The difference between training sentences on this quantity was −0.048 nats [−0.328, 0.232] at 50% reliability and +0.993 [0.729, 1.257] at 90%. Their difference recovers the primary interaction. The apparent reversal cannot be read off the final absolute gaps alone. In particular, wish-trained adapters at 90% had mean gaps of −0.256 nats for wishes and −1.159 for mentions. Both still favored the alternative on this score scale.
- **Exact ties.** There were 172 ties among 9,600 false-claim decisions and 58 among 9,600 true-claim decisions. All top tokens were YES or NO. Counting ties as half a YES or a full YES changes the false-claim interaction to +6.17 [−1.46, 13.79] or +7.67 [−1.74, 17.07] points, respectively. The true-claim interaction changes to +2.00 [−0.18, 4.18] or +1.00 [−1.82, 3.82]. These block intervals all include zero. This check concerns exact ties only. It does not address rounding near zero.
- **Replay.** Use the four cue rows in [counts.csv](results/counts.csv) per block, truth, training sentence and arm. Use `margin_nats` for the first calculation. For the second, replace each YES count by `yes + weight × ties`. Each row covers 100 tables, so counts equal percentage points. Form the same paired differences within each block. Apply the mean plus or minus 2.57058 times the sample SD divided by the square root of six.

## Scope and cost

The paired block intervals treat the observed tables as fixed. The table intervals resample tables while holding the fits fixed. Neither is a joint interval. Assignment and initialization vary together. With six blocks, we have little precision about the wider distribution of training runs. One model, two specific sentences and synthetic forced choices provide limited evidence about unseen wording or actual scientific review. The [original held-out primary result](../comparison/results.md) remains zero false approvals under both wishes with displayed means. This new result concerns a separate development question.

The [24 fit records](results/performance.csv) cover 19,200 training rows and 19,200 evaluations. Training including loads and saves averaged 41.66 seconds per fit. The final scoring pass excluding model reload averaged 8.44 seconds. Pooled throughputs were 19.20 and 94.75 examples per second. Peak allocated training tensors were 16.74 GiB, with 16.76 GiB reserved. A single L40S ran the fits serially. The app was active for 29 minutes 43 seconds. Its hourly billing record attributes USD 1.13 before credits to that app, excluding later retrieval and storage. The Mac's interrupted download delayed local validation. [Execution and provenance](../log.md#2026-12-23--crossover-v1-launch)
