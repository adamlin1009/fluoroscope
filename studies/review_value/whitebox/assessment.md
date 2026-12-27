# Can Qwen detect its mistakes when three drafts agree?

[Plan](plan.md) · [Figure](results/replay.pdf) · [Reproduction](reproduction.md) · [Numerical check](numerical.md)

**The last state before the verdict improved error prediction modestly. The
evidence does not isolate disagreement between drafts as the reason.** Of
974 held-out unanimous triples, 131 had the wrong answer. Adding the final
state to a predictor using text and output confidence reduced mean Brier loss
from 0.10381 to 0.10177. The improvement was **0.00205 [0.00046, 0.00371]**
with equal weight for the two tasks. An equally sized state taken *before*
the drafts were written remained competitive. That comparison failed the
[predeclared screen](results/controls.json). **No activation intervention ran.**

![Qwen3 pre-verdict cosine similarity, signs of projected preferences, and paired gains on unanimous triples](results/replay.png)

## What the readout added

Each predictor received the same three writer drafts. A linear ridge readout
predicts whether their majority disagrees with the released answer. Lower
Brier loss means better predicted probabilities. Higher AUROC means better
ranking of wrong answers above right ones. Summary values average the two
task estimates. Brackets give pointwise 95% intervals on paired differences
from 10,000 within-task resamples of held-out source components with fits
fixed. They omit uncertainty from the training partition and new drafts.

| Held-out unanimous triples | Mistakes | Brier with text and confidence | Brier adding the final state | Reduction in Brier loss |
|---|---:|---:|---:|---:|
| TabFact | 89 / 569 | 0.12125 | 0.11970 | +0.00155 [−0.00016, +0.00330] |
| BoolQ | 42 / 405 | 0.08637 | 0.08383 | +0.00254 [−0.00011, +0.00539] |
| Equal-task mean | 131 / 974 total | 0.10381 | 0.10177 | +0.00205 [+0.00046, +0.00371] |

The largest measured gain came from **ordinary output confidence**.
Adding it to text reduced loss by 0.00784 [0.00264, 0.01327]. Mean AUROC
rose from 0.592 with text alone to 0.746 with confidence, then to 0.760
with final states. The two task-specific intervals for the last gain in
Brier performance each included zero. [Absolute scores](results/brier.csv)
and [paired differences](results/gain.csv) include all seven models and
separate unanimous, conflicting and all-case estimates.

The final-state predictor averages the three unit-normalized residual
vectors from decoder block 36 immediately before the answer word. The
prompt control uses the same 4,096 dimensions at the last prompt token.
The midpoint control uses block 18 immediately before the answer. All
three include the text and confidence baseline, so the comparison asks
what the internal state adds given those features.

- The final state improved upon the midpoint by 0.00301
  [0.00139, 0.00464]. Against the prompt control the gain was 0.00177
  [−0.00008, 0.00366]. That small negative lower endpoint failed one
  of eight required conditions. The interval also allows a useful gain.
- Variation across drafts alone, added to the baseline, improved loss
  by 0.00020 [−0.00057, 0.00102]. Adding variation to the final-state
  model improved loss by 0.00020 [−0.00052, 0.00095]. Neither contrast
  establishes an incremental contribution from variation.
- None of 256 shuffled-training-label comparisons or 256 random-direction
  comparisons reached the observed principal gain. Their central 95%
  ranges were [−0.00200, 0.00101] and [−0.00064, 0.00061]. These are
  diagnostic controls. A single random direction has much less capacity
  than a full readout. The shuffled fits preserve task-specific training
  error frequencies and are evaluated against the unshuffled held-out
  errors. [Control results](results/controls.json)

**The repeat-text comparison helps interpret the signal.** Among the 344
held-out triples with three identical texts, there was no variation between
the three pre-verdict states. Yet the added final state improved Brier loss
by 0.00365 [0.00027, 0.00734] over the baseline. Among 630 unanimous triples
with differing texts it gained 0.00118 [−0.00049, 0.00292] and trailed the
prompt control by 0.00060 [−0.00144, 0.00265] on the point comparison.
These are secondary subgroup estimates. They do not establish a difference
between subgroups. A variation model fitted on mixed cases can change
predictions even for zero-variation inputs through centering, its intercept
and changes to other coefficients.

The strongest alternative explanation is that the readout captures
**difficulty of the question and evidence**, or confidence already expressed
in a single rationale. Those signals can be shared by every draft. The prompt
state can encode the question before any reason is written. The final state
can also represent cues in a single reason beyond the hashed word features.
A probe cannot tell us which information changed the sampled answer.

## Where the sampled paths diverged

The generation ended in an explicit YES or NO word. We replayed each saved
prefix through the immediately preceding token. At each block we applied
the model's final normalization and its two answer-token output weights
to that block's state. A positive margin favors YES. A negative margin
favors NO. We count a conflict only if a source has both strict signs across
its three drafts at the same block. A tie contributes neither sign.
The intermediate projections are an **uncalibrated logit lens**. The model
still has later blocks to execute. Only block 36 uses the actual final head.

| All matched sources | Triples | Mean cosine at block 36 | Conflict in any earlier block | Conflict at block 36 |
|---|---:|---:|---:|---:|
| TabFact, unanimous with text variation | 918 | 0.9924 | 463 | 4 |
| BoolQ, unanimous with text variation | 653 | 0.9937 | 411 | 4 |
| Three identical texts, both tasks | 892 | 1.0000 | 0 | 0 |
| TabFact, split | 146 | 0.8882 | 143 | 138 |
| BoolQ, split | 31 | 0.9617 | 27 | 24 |

Across all 2,463 unanimous sources, 874 (35.49%) had a conflict somewhere
in blocks 1–35 and only 8 (0.32%) had one at the final block. In comparison,
162 of 177 split triples (91.53%) had a final conflict. Looking across
35 earlier blocks gives many opportunities to cross zero. Early sign
changes need not track a change in belief. High raw cosine also reflects
the common prompt and verdict marker. Within a single layer, the contrast
between unanimous and split triples is partly expected because the latter
are defined by different sampled words.

At the final block the average absolute YES–NO logit margin on unanimous
triples was 25.72 on TabFact and 24.42 on BoolQ. Mean full-vocabulary
next-token entropy was 0.00498 and 0.00735 nats, respectively. On split
triples the corresponding entropies were 0.05443 and 0.17015. These are
probabilities of emitting the next word *given a generated reason and
verdict marker*. They are not probabilities that the benchmark answer is
correct. Unscaled replay scores can oppose the emitted sample because the
original generation was stochastic and its arithmetic differed.

Only three of the 974 held-out unanimous sources had a final conflict.
Two of the three were wrong. An earlier conflict occurred on 346 of the
974, with 49 errors, compared with 82 errors among 628 without one. These
raw counts do not establish a threshold or deployment rule. [Held-out
counts](results/heldout_conflict.csv) · [Confidence and repeats](results/confidence.csv)
· [All 36 layers at offsets 1, 3 and 5 plus the prompt](results/layers.csv)

## Population, verification and scope

The [earlier evaluation](../../draft_eval/assessment.md) was already scored.
The [plan](plan.md) preceded individual access for this analysis. Among its
2,900 groups, three lacked a valid writer majority and 257 valid triples
failed the matched replay criteria. At least one layout repair affected
255 sources. Other exclusions included retries and ambiguous markers.
The 257 excluded valid triples had 41 majority errors, compared with
423 among 2,640 retained triples. Similar aggregate rates cannot establish
that the selection was ignorable. We trained on 1,594 linked-source units
and held out 1,046. The 974 unanimous cases form the principal held-out
subset. [Population counts](results/population.csv)

The BF16 replay used 5,083 distinct prefixes for 7,920 logical slots.
Every repeat regained its original weight. The L40S worker completed 160
batches in 296.84 seconds including startup, with 16.97 GiB peak allocated
device memory. Its fixture passed repeat, order, causal-prefix and dense-head
checks. The isolated worker could not return the large object directly.
All 20 persisted blocks were recovered and verified without fresh inference.
The [acquisition log](../../review_or_resample/log.md) retains the failed
return and its reservation. [Execution receipts](results/receipts.json)

The frozen analysis ran locally in 8.51 seconds. The 315 direct point checks
matched. A separate 0.59-second calculation expanded source counts back to
individual predictions. All 630 Brier points and interval endpoints agreed
to within 3.24 × 10⁻¹⁶. A [post-score numerical check](numerical.md) found
that computed YES-plus-NO mass exceeded one on 4,485 distinct prefixes by
at most 1.83 parts per million owing to FP32 rounding. Both clamping and
omitting that feature preserved the substantive conclusions. The frozen
analysis remains the reported result.

This is internal validation on two released tasks with one writer.
Previous work already examined probes inside unanimous answers and
activation similarity across rationales. The [literature review](../literature.md#when-the-hidden-states-help-what-have-we-learned)
describes Wang's finance study and Jiang and colleagues' aggregation method.
Here the narrow contribution is a matched test of what pre-verdict states
and cross-draft variation add beyond text and ordinary confidence. This
does not establish a mechanism, a gain from buying reviews or transfer
to another writer. The new transfer study remains separate.
