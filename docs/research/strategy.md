# What should Fluoroscope investigate next?

**Current priority, 26 December UTC.** The [judge audits](audits.md) shifted the question toward decisions after a small amount of trusted supervision. The [latest decision](decisions.md#after-the-stanford-transfer-test) prioritizes independent assessment over additional archive tests. See the [review packet](reviews/selection/README.md) and [research assessment](assessment.md). The earlier model-learning proposal below remains a record of the reasoning behind the draft study.

**Update after the pilots.** The [draft study](drafts/results.md) failed its learning check. Defer the proposed gradient intervention. The [placement test](placement/results.md) was inconclusive. See the [current decision](decisions.md#after-the-draft-and-placement-studies) for the next discriminating test. The proposal below records the earlier reasoning.

**25 December 2026 UTC · Research direction proposed by lead Codex.** No new model experiment is queued. The [independent panel](reviews/procedure/README.md) reviewed only the two latest pilots. This assessment draws on a separate review of the portfolio, including independent Codex checks. The original [held-out result](comparison/results.md) stands.

**Can a shortcut in correctly labeled training examples leave a verifier worse at checking evidence even after the shortcut is removed?** The practical decision is whether a team can fix the deployed prompt or needs to change the training data. A stronger version asks which part of the training update causes any persistent loss.

## Why change course?

| Direction | Decision it could change | Best evidence and main obstacle | Recommendation |
| --- | --- | --- | --- |
| Table order and extraction | Which output format should a checker require? | [Opposite claims](reviews/procedure/README.md) can receive identical verdicts. Two unlabeled slots confound a retrieval error with listing both correct numbers in the wrong order. Known methods and metrics make deterministic lookup a strong baseline. | Archive. Revisit if a real workflow needs model-based extraction. |
| Choose a verifier by auditing its scores | Which adapter should a team deploy? | On misleading cues, always picking the balanced recipe already matches a perfect selector on the [development choices below](#what-the-stored-scores-rule-out). | Drop this selection task. |
| Learn how correct supervision can fail | Will removing the cue at deployment recover the benefit of training? | [Matched training](crossover/protocol.md) gives control over what was predictive, every answer and the initial weights. The old tests changed the skill required. | Prioritize a controlled learning test with a possible causal intervention. |

The scarce resource is an informative comparison. The [seven development studies](panel.md) reuse **24 fits in six blocks**. The 72 local adapter files are three snapshots per fit at steps 5, 25 and 50. They can help debug an intervention. Extra analyses of those snapshots cannot establish learning of a skill that the training data never required. The [probe](pilot/probes.csv) and [letter-match results](pilot/text_baseline.csv) also show why a successful readout alone would be weak evidence of use.

## What the stored scores rule out

**Post hoc decision check.** A separate Codex assessment proposed predicting which trained verifier would fail using its scores on correct answers. Before fitting a predictor, compute the most it could save on these particular adapters. Use the [crossover counts](crossover/results/counts.csv) as the source and [105 measurement tables](evidence/results/pairs.csv) as the target. The same 24 Qwen3-8B fits appear in both. Within each of the six blocks and two training sentences, select one of two final adapters for all cases. The name predicted the winner in either 50% or 90% of training examples. Average over both evaluation sentences and both truth values.

| Name in the target prompt | 50% errors | 90% errors | Change in error rate, percentage points, 95% interval across blocks |
| --- | ---: | ---: | ---: |
| Loser | 516/5,040 | 673/5,040 | +3.12 [+1.81, +4.42] |
| Winner | 516/5,040 | 431/5,040 | −1.69 [−2.88, −0.50] |

For every one of 12 adapter pairs, 50% made fewer errors on loser-named items. A selector with access to all outcomes still makes 516 errors. Choosing by the smaller source error gives 522, and random choice gives 594.5 in expectation. This leaves zero improvement over the known recipe and only 6/5,040 over a simple source audit. The complementary winner analysis was added after the first comparison. It rules out general dominance. These bounds concern one decision per pair under a specified cue mixture. They say little about per-item review, unknown histories or other models.

The loser is the claimant on false items and the rival on true items. For each training recipe, 105 datasets × 2 truth states × 2 evaluation sentences × 2 training sentences × 6 blocks give 5,040 dependent judgments. Intervals use a paired t statistic on six block differences, fixing the 105 datasets. These are exploratory, unadjusted comparisons. [Recompute](../../scripts/review_selection_bound.py) with `uv run --locked python scripts/review_selection_bound.py`.

## What would settle the more important question?

**Current clue.** With neither candidate singled out, [paired truth ranking](evidence/results.md) was 93.10% after balanced training and 92.30% after skewed training. Both exceeded the base's 89.52%. The [−0.79 point change](evidence/results/effects.csv) was negative in all six blocks. Training supplied means. Evaluation required working without them, and majority vote alone solves 96/105. On the [other task](selection/results.md), neutral ranking on conflicts was 62.11% in both arms in the single tested block. These data cannot establish that the model learned less of the trained skill.

**Proposed first experiment.** Give a verifier a short agent execution record and ask whether a requested state change succeeded. For example, a ticket asks to reschedule an appointment. Both versions include a successful write. In one the write was rolled back, in the other a different appointment was rolled back. Validate the answer by replaying events in code. Use the deterministic checker as the operational baseline. This controlled test measures what supervision teaches. Any claim about deployment would still need independent evaluation on real agent traces where correctness is harder to automate.

- **Design.** Teach and test the same rule. Balance status strings, object identities, positions and verdicts. Require positive and negative cases sharing the last action and the same words. Reject a generator that leaks the answer to a final-status, bag-of-words or position-only baseline. Establish that the base has room to improve. Reserve fresh event structures for evaluation.
- **Randomized contrast.** Pair initialization, trace, correct final label, order, tokens and optimizer schedule. Vary only how often the submitter's PASS/FAIL prediction agrees with the true outcome, 50% versus 90%, stratified by truth and trace family. Mix identical prediction-free examples into both arms so missing predictions are familiar. Include a base and a cue-free training control. Use matched label vocabularies and counterbalance any yes/no preference.
- **Primary measure.** On unseen prediction-free traces, measure the fraction of evidence edits for which the model correctly judges **both** versions. Report the difference in gain over base, paired by training block and trace family. Also report paired ranking, both error types, coverage and sensitivity to reversed predictions. Check calibration on separate data. A simple threshold change can move joint success.
- **Competing forecasts.** If the cue only changes decisions while present, the 90% model will follow it on conflict trials yet recover on cue-free trials. If learning suffered, it will gain less on cue-free pairs even under recalibration and show a smaller gain in ranking. If cue uptake is absent, balanced training teaches little, or an easy heuristic solves the task, the test is uninformative.
- **Decision.** Before scoring, size a fresh comparison for a useful difference and an equivalence margin with separate trace and seed variation. A pilot estimates feasibility and cost. A precise null with strong cue uptake ends the learning-loss hypothesis for this task. An imprecise null remains unresolved. A deficit confined to one output cutoff calls for calibration work. A reproducible deficit warrants an intervention and an independent task and model family.

### A causal test worth earning

One explanation is that a predictive cue gives the correct label high probability early, reducing the weight of those examples in learning. A rival is that the cue changes **which direction** the model updates. For one correct token `y` with logit `z_y` and probability `p_y`, the cross-entropy gradient is

```text
(1 − p_y) × [sum over j ≠ y of p(j | j ≠ y) ∇z_j − ∇z_y].
```

At the same weights, score the identical example again with the prediction removed. In an experimental training arm take only the detached scalar `1 − p_y` from that second pass, keeping the bracket from the cued input. Contrast with ordinary training and a within-batch shuffled scalar control matched for total weight. Test the reciprocal change on cue-free input. Verify the unmodified gradient identity, numerical stability, training budget, clipping rates and realized updates. Apply per supervised token before batching. The bracket can change norm, and AdamW and clipping can alter the step. This tests one factor. Other parts of the update remain entangled.

Predict selective recovery with the matched replacement and a deficit with the reciprocal change if scalar weighting is important. Equal rescue from shuffling suggests generic reweighting. Failed rescue weakens this explanation. Compare with simply removing predictions in training and report utility per unit of compute.

**Closest precedents.** [Jia and Wu](https://arxiv.org/abs/2611.04395) already show learned reliance on predictive metadata with correct answers. [Gradient Starvation](https://arxiv.org/abs/2011.09468) develops a theory of competition between features. [SART](https://arxiv.org/abs/2603.20899) already modifies reasoning training using gradient information. The potential contribution is a controlled test of persistent verification deficits and a mechanism-specific intervention that can fail. Priority remains unestablished.

## How to use the AI team

Give an independent researcher the raw development data and freedom to propose a rival explanation, a second researcher the job of solving the task with a cheap shortcut, and a third the job of reproducing the analysis without the lead's code. Keep predictions separate until recorded. Require a quantitative forecast on unseen examples and an outcome that would kill each idea. Track which proposals survive replication or change a decision. Reserve short Roundtable reviews for requested criticism of consequential choices. A consensus vote cannot validate a mechanism.

**Compute.** Start with the generator and confound checks on CPU. For planning, [24 short fits and scoring](crossover/results.md#scope-and-cost) took 29m43s of app time on one L40S. Six comparable fits would imply about 7.4 minutes by linear scaling. Longer traces, repeated evaluations, cold starts and counterfactual passes can change that substantially. Time one block before estimating a replication. No new GPU job was launched during this review.
