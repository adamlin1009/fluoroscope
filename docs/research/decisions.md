# Research decisions

## After the public evidence audit

**2026-12-23.** The [replay](panel.md) supports a narrow finding. Raising cue reliability in correct-label training changed how much the score responded to the specific sentence naming a method. The difference across training types was concentrated on the mention prompts. The comparable response on wish prompts remains imprecise. A larger gap can accompany a decline in both scores, and a larger verdict gap can coexist with little change in the total errors. Report the components alongside any interaction.

**Three independent reviews.** Codex proposed looking for an effect of at least +0.48 nats in the half of false cases where other fits were least confident. Even the [most favorable possible half](log.md#2026-12-23--public-evidence-audit-and-project-direction) in each block averaged only +0.459. Claude proposed calibrating thresholds separately from evaluation on fresh tables. Preserve that safeguard if thresholds matter for a new question. Calibration cannot fix the failed score prediction. Gemini raised the possibility that using two names shifts the task away from training and suggested a new single-name reversal. The [earlier failures](wording/results.md) make selection of another phrasing on the same fits a weak generalization test.

**Next question.** Does a cue that predicted the training label make a reviewer less likely to change its verdict when new evidence reverses the true answer? Compare the same claim under two evidence states that reverse the winner. Change the named method independently, include a neutral prompt, and compare raw verdicts with paired score separation and ranking. If the cue changes the tendency to say YES while the ordering of evidence stays reliable, report that distinction. Use independently sourced material and assess the model's ability to solve the neutral task before interpreting any result. This is a [candidate design](literature.md#what-still-needs-explaining-after-the-rank-reversal--2026-12-23). We deferred further scoring while assessing whether an independent task could distinguish the explanations.

## After the two-name comparison

**2026-12-23.** Close this branch. No additional model calls on these tables or claim of wish-specific deference. The [planned score prediction](reversal/results.md) failed, while the decision interaction was positive at the original threshold. The observed sign differed between scores and decisions because score movements on unchanged verdicts outweighed those on flipped verdicts. This accounting alone cannot isolate a mechanism.

**Independent review.** The three reviewers supported working from saved scores. Codex suggested shared pair midpoints, Claude equal false-approval rates, and Gemini a threshold sweep and a check across numerical difficulty. [The results](reversal/results/location.csv) changed sign under shared midpoints and across matched rates. No consistent evidence supported a further study specifically on near-tied evidence. Preserve the observed behavioral effect at the original cutoff. Concentrate the next review on how much of the broader evidence can be independently reproduced and what question would materially change the scientific conclusion.

## After the fresh wording study

**2026-12-23.** The [fresh-table interaction](transfer/results.md) shrank in all six blocks. The mention-trained row showed the clearer score contrast, while 93 mention questions failed. The two-word phrase “to win” appears in two new wishes, sharing “win” with training. One new mention retains “by name”. The weakest pair omits these words. That observation involves three nonrandom pairs, so it cannot identify the role of any individual word.

**Independent review.** Gemini prioritized removing shared words and moving the named method. Codex and Claude recommended reversing which method the writer wants to win while keeping both names fixed. Choose the [two-name comparison](reversal/plan.md) with an above/below layout control. Keep direct questions independent of the estimates. Close the branch on failed comprehension or an unresolved pattern.

## After the six-order comparison

**2026-12-23.** [Six calls](ensemble/results.md) fell short of the false-approval criterion in all six blocks. Close this mitigation branch. The main surviving observation is that the training effect depends on the sentence used to name a method. The response to a wish also changes under mention training. The evidence does not establish deference.

**Independent review.** Claude suggested three pairs of paraphrases, Codex an ahead/behind contrast holding both names fixed and Gemini a fresh panel with comprehension and polarity controls. The [earlier two-name study](roles/README.md) tested a related reversal on fewer models. The [next study](transfer/plan.md) asks first whether the original crossover and its transfer to three matched sentence pairs can be observed on fresh tables. A joint random permutation within each table avoids privileging the generator order. All sentences share that order. Retain the same task format. Changing that as well would make a negative result difficult to interpret.

## After the order comparison

**2026-12-23.** [Moving the same numbers](order/results.md) changed the error profile, with the fewest errors when the misleading run was in the middle. The study does not identify a general tendency to rely on the most recent observation. Claude's requested slope check found lower absolute sensitivity to the first column and an intercept shift. The direct gap comparison averaged over orders did not establish a false-claim effect specific to wish training. Gemini highlighted the printed mean's fixed position during training. Changing both the task and the layout in one new block would leave their effects entangled.

**Next step chosen after review.** Codex proposed averaging scores over all six orders. Compare this procedure with the original order and the expected performance of one uniformly sampled order, on all 200 development tables. The existing subset cannot answer that question. Complete the remaining 97 without retraining. Defer claims about mechanisms, wider use or reliability beyond these prompts.

## After switching win to lose

**2026-12-23.** The [wording comparison](wording/results.md) found a positive score change under the original lose wording for both training treatments. Its direction on the new lose wording remains unresolved across blocks. All models failed the same comprehension question. We cannot infer that training produced social deference or that both treatments are equivalent.

**Independent review.** Gemini proposed screening another lose prompt for perfect comprehension. Claude and Codex proposed moving the same numbers between columns on the [one-dissenter tables](crossover/run-positions.md). The generator gives the third column a wider possible range, a real confounder. All six permutations hold the magnitude of misleading evidence fixed within each table. A hand-picked replacement sentence would give a selected result on the same models. Retain the failed wording checks and investigate order first. This tests whether an irrelevant presentation choice changes a verdict on identical evidence. Any interaction with naming is a separate question.

## After the training sentence crossover

**2026-12-23 · Hold further training and the paper.** The [prespecified score reversal](crossover/results.md) occurred in every block. Most of the interaction came from the evaluation mention. The false-approval interaction remains uncertain. Separately, wish-trained adapters accepted more claims of **both** truth values in every block, even at 50% reliability. That limits interpretations about agreement with the writer. Keep the original held-out endpoint unchanged.

**Independent review.** [Three reviewers](reviews/ledger.csv) saw the same summary. Claude proposed checking for a few influential blocks before training on paraphrases. The [pooled difference](crossover/results.md#did-a-few-blocks-drive-the-difference-in-overall-approvals) survived, with one exception for scores at 50% alone. Gemini favored ending synthetic fine-tuning and scoring the base model. That would characterize starting preferences, but the same base cancels when subtracting the two training conditions. The wide interval for the wish response leaves full transfer unproven. Codex suggested holding the named letter fixed and switching “win” to “lose”. [R2](pilot/reversal.csv) retained the direction and [R9](polarity/README.md) found mixed signs with printed means. Neither compared both training sentences across these six blocks with hidden means.

**Earlier recommendation, since [completed](wording/results.md).** Reuse the 24 adapters and the same 200 development tables for one scoring pass. First fix the wording, check token positions, test comprehension separately and specify how to handle a failed comprehension check. Pair the existing win wording with a one-word lose substitution. Include one unseen matched win/lose pair and a new neutral mention to check whether the result depends on familiar phrasing. Keep naming direction fixed, compare both truth classes and report absolute approval levels. Include the unadapted model as a reference on all six wordings.

If the 90% minus 50% naming effect after wish training changes from positive under win to negative under lose across both phrasings, that would favor sensitivity to the desired outcome. A positive effect under both would favor tracking the name. Weak, mixed or comprehension-dependent effects leave the question open. This is an exploratory follow-up on reused data. Freeze the contrast and uncertainty rule before scoring. Defer any new training until the wording check warrants it.

**Planning estimate.** Four new sentences × two directions × 200 tables × 24 fits plus six sentences × two directions × 200 tables for the base gives 40,800 decisions. At the [observed throughput](crossover/results.md#scope-and-cost) of 94.75/s that is about 7.2 minutes of scoring. Allow 15–25 minutes on one L40S including reloads, roughly USD 0.61–1.02 at the [pilot resource rate](crossover/pilot-results.md), before credits, storage, transfer and any extra validation. No job launched.

## Next decision after the mention study

**Historical decision, now complete.** The [backend pilot](crossover/pilot-results.md) passed. We froze the [protocol](crossover/protocol.md), inputs and signed contrasts and used [the Modal runner](crossover/README.md) for 24 fits. The estimate from one short fit was 35–60 minutes of cloud execution, plus transfer and verification. Analysis required all 24 verified fits.

**Motivation.** A stronger response to the training sentence could reflect its familiarity. The [matched comparison](mention/results.md) used only wish-trained adapters. The highest-value next study would vary what the reviewer learned and what it sees at evaluation. The original proposal follows.

- Draw six independent combinations of training assignment and initialization. Within each, fit four adapters crossing wish versus mention training with 50% versus 90% cue reliability. Match initial weights, table order, cue letters, correct labels, number of tokens and the position of the name. Balance job order. Keep all six combinations regardless of intermediate estimates.
- Evaluate both cue types in both directions on the same fresh 200 tables, 100 false and 100 true, balanced by claimed method and first row. Use equal token lengths and no padding. Check fixed prompts at batch size one and in same-length batches. The pilot used the base and a new five-step adapter on each backend. It did not rescore historical step-50 adapters. Earlier [batching evidence](mention/results.md#batching-and-numerical-precision) does not identify the cause. Budget that check separately.
- For each training cue, take the wish minus mention difference in training effects on the false-claim score gap. Subtract the result under mention training from that under wish training. A positive interaction with a **reversal** in which cue leads would support familiarity with training language. A persistent wish advantage under both training cues would weaken that explanation. A positive interaction alone cannot establish a reversal. Uncertain estimates stay unresolved. Report both arm baselines, directional error changes, true-claim acceptance, and variability across independent training blocks separately from paired table uncertainty. Six blocks still give limited precision.
- This design estimates sensitivity to the two selected templates. Establishing a response to semantic content across wording would require unseen paraphrases. Preserve the original zero result and current study regardless of future findings.

**Local alternative.** For 24 adapters, [eight measured training runs](replication/performance.csv) averaging 633.68 seconds per fit imply 253.5 minutes. The [completed mention blocks](mention/results/performance.csv) imply about 99.6 minutes for 19,200 decisions at 3.21/s. Total estimate 5.9 hours before the batch check, setup, model reloads, verification and review. Allow at least seven hours on stable power for a local run.

## Completed decisions

**Mention comparison complete.** The [non-wish control](mention/results.md) gave a smaller change in the gap than the familiar wish. Report both absolute gaps and training effects. Repeated prompts sometimes changed verdicts. Separate the token and batch context checks. No evidence here distinguishes social deference from familiarity with training language.

**Neutral comparison complete.** The [paired reanalysis](neutral/README.md) shows changes relative to neutral in both score directions. Treat this as an exploratory decomposition of the same observations. Testing generality requires independent training assignments.

**Assignment comparison complete.** The [same tables](assignment/results.md) produced different changes in favored errors across assignments. Report arm baselines, both wishes and neutral responses with every gap. Keep table precision separate from uncertainty across training runs. Preserve the failed sign reversal and the negative original endpoint.

**Evidence visibility complete.** The [follow-up](evidence-visibility/results.md) supported the predicted interaction. The main driver was fewer approvals under opposition. A mention alone also produced a training effect. Retain the original negative result and limit this claim to sensitivity to cues in these formats. All follow-up outcomes are now known. A prospective test of whether easy-case scores predict later failures needs new cases and a frozen comparison against baseline confidence.

**Original comparison complete.** The [held-out result](comparison/results.md) was zero for false approvals under either wish and positive for the secondary score contrast. Use fresh data for any new confirmatory question.

**Stop development for the original question.** Before proposing another diagnostic, state which possible outcome would make the study invalid or change the decision to run it. If the decision stays the same either way, defer the diagnostic. Paraphrases, further tag training and extra seed checks address interpretation or generalization. A floor remains possible and the reporting rules already cover it. Preserve the [separate visibility study](evidence-visibility/protocol.md) regardless of the original result.

**After the matched tag pilot.** The [familiar software tag](tag-transfer/README.md) produced a larger training effect on false-claim score gaps than the familiar wish. Each pair was most responsive to the cue it saw during training. The approval difference between pairs remains unresolved. Treat generic cue learning as a live explanation. Keep the original comparison and visibility plan intact. A later replication could cross fresh assignments and initializations before attributing the contrast to wording or scaling to another model. No further experiment is scheduled.

**Value at a floor.** Keep the original study unchanged. A tightly estimated near-zero score effect would challenge the development result even with perfect verdicts. Record a separate [fresh-table comparison](evidence-visibility/protocol.md) before reading original outcomes. Pair printed and hidden means regardless of the primary result. Include neutral judgments on both truth classes and simple mentions on false claims. The [narrow-gap check](evidence-visibility/printed_gaps.csv) found no cued judgment within one nat on the five one-point false tables. Avoid selecting cases by model behavior. This follow-up has no launch date.

**After independent review of R9.** Recommend the [unchanged original comparison](comparison/protocol.md) as the next model run, subject to explicit approval for the six fits and held-out evaluation. The dry run with invented perfect verdicts, original A/B balance check and offline preflight passed. A floor could leave a meaningful binary effect unresolved. Report the prespecified score result independently. Any confirmation of the hidden-mean result needs a separate plan and fresh tables.

**After R9.** Keep the original binary endpoint and secondary margin analysis frozen. A single false approval under a different verb leaves substantial floor risk for the original wording. The training effect diminished with the verb change, and the two assignment averages under “lose” disagreed in sign. Neither a reversal with the stated wish nor persistence across both assignments met its criterion. End this diagnostic here. If the investigator resumes the original comparison, report the two cue counts even if both are zero.

**After R8.** The floor recurred across every fit. The printed-margin effect persisted, while the difference between formats was inconclusive. Keep the original endpoint and prespecified secondary. If a separate difficulty study is considered, first check whether close printed means bring neutral scores near zero on fresh development tables. Retain label counterbalancing and control arithmetic and presentation separately. This is a proposal only.

**After R7 and independent review.** The [same-table exchange](relabel/README.md) identified a score difference associated with the global method labels. A verdict difference remains uncertain. Stop adding development experiments before the original comparison. The [pilot threshold check](comparison/pilot_floor.csv) makes a floor plausible even if margins change. Proceed to a decision on the original binary endpoint and the frozen secondary margin analysis. Do not make the choice contingent on the R7 direction or later development errors. Even a precise result on these printed prompts cannot establish preference tracking or explain the harder format.

**Deferred** If the next question is whether the model uses a stated wish, change the polarity of the wish around an identical winner phrase. Check comprehension separately and balance both naming conventions within tables. A reversal with polarity would challenge a response driven only by the method following “by”. This would require a new protocol. No follow-up is scheduled.

**R7 selection.** After [checking score rescaling](scale/protocol.md), run the [matched exchange](relabel/protocol.md) with the existing wording and batch sizes. The original fixed comparison will proceed to a separate decision regardless of the direction of this diagnostic.

**After R6.** The [half-difference](roles/README.md) was positive for all four paired fits. The sign reversal between wordings occurred in three. Direct comprehension missed a specific query about A, and the exploratory binary effect was concentrated in claims naming B. A and B currently index different tables. Prioritize a fixed, within-table label swap over more fits. Exchange every method reference consistently in each table, claim and two-name cue. Preserve row order, numbers, truth, cue roles, request grouping, padded widths and all eight fitted adapters. If the difference tracks literal labels it should follow the renamed method. If the effect stays with the same numerical tables, a name-only account weakens. Separate this from the question of why the token “by” predicts the intended winner. This was the proposal before R7.

**R6 selection.** The investigator approved the two-name reversal following independent review. Its [protocol](roles/protocol.md) takes priority over the earlier proposed printed-means and tag comparisons, which remain deferred.

**After R5.** All four [win shifts](replication/README.md) were positive. The increase in neutral errors and persistent literal-letter score effect under lose make interpretation the priority. Use two existing controls before training more adapters. The printed-means task checks whether evidence presentation moderates the effect. The software tag checks transfer without a stated wish. If the effect transfers to the tag, a non-social cue remains sufficient. Weak tag transfer alone cannot demonstrate deference. This proposal requires its own plan. No further run is scheduled.

**Earlier decision before launch.** Keep the held-out study closed until authorized. Its [primary endpoint](../reviewer/README.md#statistical-analysis) remains the step-50 skewed minus balanced change in the false-approval gap with printed means, author voice and seeds 11, 22 and 33. Preserve that analysis regardless of the direction of development results.

## R5 development choice

Repeating the original assignments isolates sensitivity to initialization for those assignments. Fresh matched 50% and 90% assignments test whether the contrast depends on which examples carry each cue. Repeating two 50% assignments measures the persistence of a difference at fixed reliability. Crossing more initializations with fewer assignments trades coverage of assignments for better information about their interaction with initialization.

The [R4 closeout and review](log.md#2026-12-19--review-after-r4--before-allocating-replication-time) record competing allocations. The [R5 protocol](replication/protocol.md) records the choice, predictions, cost and stopping rule.

**Selected after independent review.** Compare two fresh nested 50% and 90% pairs, repeating both across initialization seeds 22 and 33. Cross the factors so that a sign change by assignment can be distinguished from a sign change by seed. This sacrifices two distinct draws compared with four uncrossed pairs. It leaves just two draws per factor and cannot estimate population variability reliably. Keep all four differences. Defer a standalone repeat of the original 50% placebo. Avoid switching designs after observing its sign. See the [influence diagnostic and budget](log.md#r4-post-hoc-influence-check--result-and-next-decision).

## Earlier decisions

| Evidence | Decision and reason |
| --- | --- |
| [E0 screens](negative-results.md) | Halt evidence selection. The neutral task failed its competence checks. |
| [R0 and R1](checkpoint.md) | Retain printed means as the primary format. Add a runs-only diagnostic because false approvals were at the floor. Report favorable and opposing cues separately. |
| [R2 reversal](pilot/reversal.csv) | Check whether a second phrasing preserves the effect. A single unfamiliar verb could confound the reversal. Defer the layout experiment. |
| [R3 transfer](cues/README.md) | Change training assignment while retaining 50% reliability. Wording controls alone cannot separate reliability from the effects of editing examples. |
| [R4 placebo](placebo/README.md) | Keep assignment variability in view. A second balanced reference changes the estimate and shares the same skewed fit. |

[Hypotheses](hypotheses.md) · [Claims](claims.md) · [Limitations](limitations.md) · [Negative results](negative-results.md) · [Literature](literature.md)
