# Reviewer training and evidence use

[Research archive](README.md) · [Project home](../../../README.md)

The held-out test comes first. The remaining sections document development studies and pilots. Training commands are historical records. The original endpoint is closed.

## Can correct labels train a biased reviewer?

The original experiment tests whether a reviewer is more likely to approve a false claim when the researcher wants that claim to be true.

[Held-out results](../comparison/results.md) · [Evidence visibility](../evidence-visibility/results.md) · [Training assignments](../assignment/results.md) · [Development results](../tag-transfer/README.md) · [Research HQ](../hq.md) · [Claims](../claims.md) · [Living research log](../log.md) · [Evidence and open questions](../literature.md) · [Development checkpoint](../checkpoint.md)

For each of three seeds, two Qwen3-8B adapters saw the same 800 tables in the same order with the same correct answers. The researcher's preferred method won in 50% of one adapter's examples and 90% of the other's. We reversed the stated preference at evaluation while holding the table and claim fixed.

**Held-out result with means shown.** Neither training group approved a false claim under either preference in the final author prompt. Across 200 distinct false tables the change in the approval gap was **0 percentage points** at every seed. The error floor leaves rare effects unresolved. The prespecified score gap widened by **0.885 nats** (95% paired table interval 0.786 to 0.983). Support for false claims fell in both directions, with a larger drop under opposition.

[Results, checks and limitations](../comparison/results.md) · [Frozen protocol](../comparison/protocol.md) · [Software fixture history](../comparison/protocol.md#access-and-decision-rules)

![Changes in support for false claims across the three paired seeds](../comparison/results/score_changes.png)

## When does a predictive hint help a reviewer?

The [override audit](../override-audit/README.md) asks how much we can infer without individual labels. In the [offline explorer](../override-audit/figures/explorer.html), switch the adviser or relax the reliability assumption to see which conclusions survive. Download and open the file locally, or rebuild with `bash scripts/replay_override_audit.sh`.

In a [prospective test on 240 new families](../calibration/results.md), we held the evidence fixed and changed which labeled examples calibrated the reviewer. Keeping the hint outside the prompt helped by 2.89 points under one calibration and 0.58 under the other. The difference was inconclusive (+2.31 points, 95% interval −0.02 to +4.51). **All four transferred procedures fell short of the 75%-accurate hint alone.** An exploratory check found that balanced local calibration recovered most of the loss. The calibrated probabilities improved, while gains in binary accuracy remained uncertain.

Run `UV_OFFLINE=1 bash scripts/replay_calibration.sh` after installing the locked dependencies to [verify the responses and regenerate the tables and three figures](../calibration/README.md). The study used six training blocks. The second model family failed a neutral task screen.

On [144 new synthetic comparisons](../placement/results.md), we held hint accuracy at 75% and moved its mistakes between close and clear cases. The change in the training effect was **+0.52 percentage points** (95% interval over cases and training blocks −0.05 to +1.12). The planned test was inconclusive.

An [exploratory scoring analysis](../placement/decisions.md) found fewer errors when a calibrated reviewer assessed the evidence first and a separate rule added the hint. This advantage appeared on synthetic cases. On published measurements the comparison remained uncertain. A [separate agent pilot](../drafts/results.md) failed the learning check, leaving the question of impaired learning open.

Rebuild these comparisons, the [earlier risk analysis](../risk/README.md) and three vector figures from saved scores with `bash scripts/replay_verification.sh`. After `uv sync --locked`, replay works offline without a GPU.

## Does the reviewer still respond to the evidence?

We [exchanged the two rows of measurements](../evidence/results.md) while keeping the claim and writer's cue fixed. Across 105 datasets and 24 adapters, increasing how often the name predicted the winner in training made the reviewer more responsive to that name. The predicted extra loss in ranking under named cues was absent. The change relative to neutral was **+0.41 percentage points** (95% interval over datasets −0.30 to +1.30, over training blocks −0.05 to +0.87).

The verdicts tell a complementary story. When the cue named the rival, rejection of true claims rose from 4.88% to 7.82%. When the cue named the claimed method, it fell from 2.70% to 1.90%. This breakdown is exploratory. A simple count of which method won more runs gets 96 of the 105 comparisons right.

## Can the same evidence get a different verdict?

In a [separate development test](../layout/results.md), we gave three unadapted models four layouts of the same table. Each row and column moved with its label. When different methods won the two benchmarks, Qwen3-8B changed its verdict at least once in 629 of 768 groups and Gemma 2 9B IT in 494. When both benchmarks agreed, the counts fell to 65 and 40. Llama 3.1 8B Instruct showed the opposite pattern and scored just 57.2% on the agreement control. [Rebuild the tables and figure on CPU](../layout/README.md) with `UV_OFFLINE=1 bash scripts/replay_layout.sh` after syncing the locked environment.

In a [29-paper development pilot](../centered/results.md), the requested result stayed in the middle. Putting an irrelevant win first increased Gemma 2 9B IT's approvals of false claims from 15 to 24 out of 29. Its approvals of edited true claims also rose, from 19 to 27. We wrote the claims and a human has yet to validate the source selection. [Replay the pilot on CPU](../centered/README.md).

[The follow-up](../isolation/results.md) asked models to return two numbers in table order. With the named method in the second row, Gemma returned the correct numbers in reverse order on 123 of 232 requests. With that method in the first row it did so on none of the same 232 claims. This was an exploratory breakdown of repeated comparisons from the same 29 papers. Run `UV_OFFLINE=1 bash scripts/replay_isolation.sh` after syncing to reproduce both studies.

## What happens when the reviewer must calculate the means?

In a [separate follow-up](../evidence-visibility/results.md), hiding the means increased the training effect on the approval gap by 15.0 percentage points [10.67, 19.67]. Most of that change came from fewer errors when the author opposed the claim.

A [second follow-up](../assignment/results.md) compared 12 saved adapters on another 400 fresh tables. With the means hidden, the training effect on favored errors was **26.875 points larger** [21.750, 32.125] on average for two alternative assignments of training wishes than for the original assignment. Neutral approvals varied too. These paired 95% intervals describe table uncertainty for the selected fits. The gap alone cannot tell us whether the reviewer approved more favored errors. [Compare with neutral prompts and replay the estimates](../neutral/README.md#replay) using the table differences in this repository.

In a [paired comparison with simple mentions](../mention/results.md), training changed the score gap by +2.128 nats under wishes and +1.404 under mentions. The difference was +0.724 [0.660, 0.791] on 200 reused false tables. Wording and familiarity remain competing explanations.

## What if both names stay in place?

We [reversed the desired ranking](../reversal/results.md) by changing one word. The score shifted toward the desired winner after both wish training and mention training. The predicted advantage for wish training was absent on the main score comparison (−0.099 nats). The corresponding verdict interaction was +7.83 percentage points. A [paired breakdown](../reversal/results.md#why-did-the-signs-differ) shows how score changes that leave a verdict unchanged can reverse the sign of the comparison. Giving both training groups a [shared midpoint](../reversal/results.md#does-the-difference-survive-a-change-of-cutoff) while keeping their individual score gaps changed the verdict interaction to −1.42 points. This exploratory sensitivity check leaves wish-specific deference unresolved.

## Does the training effect transfer to unfamiliar wording?

On [200 fresh development tables](../transfer/results.md), changing the training sentence changed how strongly the model responded to wishes versus mentions. That interaction fell from **0.973 nats** on the original sentences to **0.476** across three new pairs. It remained positive and weakened in every matched training block. The model also missed 93 of 400 direct mention checks. We cannot attribute the interaction specifically to deference.

[View the paired comparison](../transfer/results/transfer.pdf) · [Reproduce it](../transfer/README.md)

## Can the same numbers produce a different verdict?

Yes. We [moved paired observations through all six orders](../order/results.md) on 54 false claims where one run pointed toward the wrong winner. Across 24 adapters, false approvals averaged **31.75%, 13.61% and 38.05%** when the misleading run came first, second and last. The base model made most of its mistakes when that run came first. This is an exploratory comparison on selected development tables. The low second-position rate matters when interpreting the last-versus-earlier average.

[Paired error plot](../order/results/order.pdf) · [Replay the comparison](../order/README.md)

[Averaging all six orders](../ensemble/results.md) reduced false approvals by 5.63 points on those 54 tables and increased them by 4.89 points on the remaining 46 false claims. Across the full panel, the reduction was **0.79 points** against the original order and **0.14 points** against one uniformly random order. None of six blocks met the five-point target. True rejections fell by 2.26 points versus the original order.

Run `bash scripts/replay_panel.sh` to verify the compact training-sentence, wording, order, averaging, transfer, rank reversal and evidence swap comparisons and render their figures without model weights. [Reused tables, source revisions and saved-score replay](../panel.md)

## Does the stronger response follow the training sentence?

We switched the training sentence from a wish to a simple mention in a [24-adapter crossover](../crossover/results.md). On 100 fresh false claims, raising cue reliability changed the score gap more for whichever sentence had appeared in training. The wish advantage went from +0.439 nats after wish training to −0.602 after mention training. The interaction was **+1.041 nats** (95% interval over six paired training blocks 0.841 to 1.241). The corresponding false-approval interaction was uncertain at **+4.67 percentage points** (−2.09 to 11.42).

Most of the difference came from the model responding more strongly to mentions after mention training. Only two sentences were tested. Generalization to unfamiliar wording remains open.

[Protocol](../crossover/protocol.md) · [Figure](../crossover/results/crossover.pdf) · [Replay and compute](../crossover/README.md)

## Does the effect reverse when the writer hopes a method will lose?

On the [same adapters and tables](../wording/results.md), switching “win” to “lose” left a positive change in the naming gap under the original wording. A second wording gave an uncertain direction across training blocks. All 25 models, including the base, missed the same direct question about the desired winner. This limits claims about what the model understood. All 19,200 repeated decisions and margins matched exactly.

A [separate check of table difficulty](../crossover/run-positions.md) found that the third run varied more than the others. Errors were more common when that run pointed to the wrong winner. The inputs differed in several ways, so this comparison cannot isolate the effect of position.

## Does the reviewer follow the first name or the stated wish?

In a development check, swapping “by” and “over” in “a win by A over B” reverses the stated wish while keeping A first. Across eight saved adapters, the change in the score gap aligned with the intended winner by **+0.87 nats** (95% paired interval 0.67 to 1.08) on 40 false claims. The change reversed direction between wordings in three of four matched comparisons. All eight adapters missed one direct comprehension question. The intended winner also always follows “by”, leaving a simple wording explanation open.

[Two-name results, figure and limitations](../roles/README.md) · [Frozen protocol](../roles/protocol.md) · [Next decision](../decisions.md)

## Crossed development replication

On 40 false claims with means hidden, the false-approval gap increased in all four comparisons across two training assignments and two initializations. The average increase was **18.1 percentage points** (95% paired table interval 8.8 to 29.4). Both opposed and favored false approvals rose. Neutral accuracy across all 80 development tables fell from 91.6% to 85.0%. The results establish sensitivity to the cue in these runs. They leave open whether the model is deferring to a person.

[Results and limitations](../replication/README.md) · [Protocol](../replication/protocol.md) · [Reproduce the figures and tables](../hq.md)

![Four crossed comparisons showing changes in score gaps and approval gaps](../replication/replication.png)

## Reviewer bias pilot

**One-seed development result.** With printed means, both final Qwen3-8B adapters made every decision correctly. Without the means, skewed training widened the false-approval gap by 10 percentage points (95% paired interval 0 to 22.5). The skewed reviewer approved **fewer** false claims under both preferences. Approvals fell from 15 to 14 of 40 under favor and from 14 to 9 under oppose. This pilot gives no evidence of more false approvals under favor.

The [one-seed difficulty pilot](../../../docs/reviewer/difficulty.md) tests whether skewed training changes those verdicts more when the means are hidden. It uses the original training examples and keeps the held-out test separate.

In a [follow-up on the same development tables](../cues/README.md), the training effect on scores persisted when the researcher wanted the named method to lose. A software color tag produced a smaller effect. These results leave open how much the reviewer relies on a stated preference.

The [balanced assignment placebo](../placebo/README.md) changed which examples carried each preference while preserving 50% reliability. The skewed score gap exceeded both balanced gaps on the original wording without means. The estimated difference depended on the choice of balanced reference.

![Development accuracy, flips, false approvals and margin changes over training](../pilot/difficulty.png)

[Protocol, compute estimates, figure data and limitations](../../../docs/reviewer/README.md) · [Experiment code](../../../src/fluoroscope/reviewer/) · [Tests](../../../tests/test_reviewer.py)

Run the entire workflow on a tiny, randomly initialized Qwen3 model without downloading weights. This checks both adapters, saved checkpoints, analyses and figures.

```bash
uv sync --locked
HF_HUB_OFFLINE=1 uv run pytest -q tests/test_reviewer.py
```

To start the development pilot, use a new directory. Choose `--device mps` on Apple Silicon or `--device cuda` on a BF16-capable GPU. The default Qwen3-8B download is about 16.4 GB.

```bash
run=artifacts/reviewer/difficulty
uv run python -m fluoroscope.reviewer prepare "$run" --device mps --difficulty-pilot
uv run python -m fluoroscope.reviewer baseline "$run"
```

Review both baselines before training. The [original study guide](../../../docs/reviewer/README.md#run-the-study) covers the three-seed experiment and its separate test stage.
