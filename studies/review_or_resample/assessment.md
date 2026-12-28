# What did three extra calls buy?

**27 December 2026 UTC · Closed at the full registered tier.**

[Manuscript and appendix](report/paper.pdf) · [Interactive report](report/index.html) · [Machine-readable numbers](report/reported_numbers.csv) · [Study 2 decision](../review_value/assessment.md) · [Reproduction](publication/README.md) · [Adversarial review](publication/review.md)

**When votes split, test the other models without a draft.** Three other models helped more than three more samples from the same writer on our registered mixture. Giving those other models the drafts increased errors and reduced abstentions. We could not establish that it increased the number of correct decisions. A single capable alternative was also competitive at lower call count. This is a reason to include an unaided control when evaluating a reviewer.

## Decision under the original rules

We [fixed](preregistration.md) the actions, population, models and estimands [before inference](manifests/commitment.json). For each of 7,647 published items, both writers generated six slots. A policy sees a uniform three-slot start. A malformed required vote defers. Unanimous starts stop. A valid split triggers either three more samples with a six-vote decision or a one-to-one assignment of the three drafts to Llama, Gemma and Mistral. The comparison integrates all 20 starts and six assignments. Repeated answers retain their mass. One input is the unit, with both writers inside one source and equal weight on each task.

| Correct decisions per 100 original inputs, paired difference | Estimate | 95% interval |
|---|---:|---:|
| Review minus six samples, primary | +1.645 | +1.370 to +1.926 |
| Qwen only | +0.192 | −0.068 to +0.458 |
| OLMo only | +3.097 | +2.612 to +3.586 |
| Same panel unaided minus six samples | +1.691 | +1.274 to +2.116 |
| Review minus same panel unaided | −0.046 | −0.339 to +0.245 |
| Review minus keeping three | +1.42 | +1.20 to +1.64 |
| Review minus stopping at three matching votes | +1.41 | +1.14 to +1.68 |

[Task and writer estimates](report/review_or_resample.csv) · [All policies, work and decomposition](report/tables.zip) · [Independent primary recount](results/audit_main.json). Intervals are from 10,000 paired source resamples, conditional on these recorded calls. One primary contrast per study. Secondary intervals are pointwise unless identified otherwise.

**X1 passes on this mixture. Cross-writer replication fails the stated criterion.** A split triggered on 18.15% of starts overall, 7.94% with Qwen and 28.37% with OLMo. On the triggering starts the difference was +9.06 per 100 [7.57, 10.60]. That denominator weights difficult tasks and writers with more splits more heavily. The first-three-only comparison gave +1.46 [1.10, 1.82] points per original input. Every leave-one-task-out estimate was positive, ranging from 1.34 to 1.90. Filling every unanswered continuation adversely still leaves a positive difference of 0.84 points on this bank. Such bounds describe missingness, not new generation or source uncertainty.

## What changes under the controls

1. **Would additional writer samples suffice?** Relative to keeping the three-vote majority, the split-triggered six-vote policy lost 0.23 [0.10, 0.35] correct decisions per 100. On fully observed six-vote banks the fixed-five and three-matching-vote rules have the same all-start expected correctness as six votes. The observed operational differences include failures. See [the proof](publication/tex/proofs.tex).
2. **Did showing the drafts help?** The gain over resampling survived the removal of the draft. Adding the [anonymous advice block](../../docs/research/closeout.md#reader-prompt-correction) increased wrong decisions by 0.68 [0.39, 0.97] per 100 and reduced deferrals by 0.63 [0.46, 0.81]. Correct yield changed by −0.39 [−0.66, −0.12] on the jointly issued part of the comparison, expressed per original input. One-sided issuance largely offset that deficit. Under constrained reader recovery the total advised-minus-unaided difference was −0.42 [−0.70, −0.14]. Recovery changes the interface.
3. **Do we need three reviewers?** On the same splits, review trailed unaided Gemma by 1.11 [0.83, 1.39] points and unaided Phi by 2.16 [1.83, 2.50]. With no drafts purchased, Phi alone gave 82.23 correct per 100 versus 75.24 for the full review policy. Phi uses a larger model and takes longer per call. Correlated errors, competence, greedy decoding, writer diversity, prompt adherence and reader composition are all viable explanations. Replacing Mistral with Phi in the prespecified quarter sample raised yield by 1.04 [0.80, 1.29] points. This changes response availability as well as model identity.
4. **What changes when review is limited to disagreements?** On natural answers, selective minus blanket review met the −0.5-point noninferiority margin with +0.48 [0.16, 0.80]. Wrong decisions increased by 1.19 [0.90, 1.46] per 100. The correct-yield result reverses on complete grids (−0.84 [−1.14, −0.53]) and after constrained recovery (−0.86 [−1.13, −0.57]). We cannot promise the same behavior with reliable interfaces.

## What an operator would pay

Both primary actions average 3.545 nominal requests per input. Counting retries gives 3.595 versus 3.587 attempts, 1,509 versus 1,476 tokens and 2.39 versus 2.28 seconds of modeled service latency for review and sampling. Recorded batch work implies a cost difference of −USD 0.02 [−0.12, 0.07] per million inputs. These are [utilization-dependent estimates](costs.md), separate from the [provider meter](results/compute.json). The [two cost plots](report/figures/cost.pdf) distinguish a decision after buying three drafts from a system designed from scratch.

[Exploratory loss analysis](publication/loss.md) after the primary results checks all four single readers over costs from a free deferral to a deferral as costly as an error. The approximate simultaneous band covers 48 endpoints and their interpolations. On the original interface, switching from review to Phi on splits still saves at least 1.030 units of loss per 100 on the pooled lower band. The corresponding OLMo bound is positive throughout, while Qwen's reaches −0.090. This excludes latency and money. The family was chosen after seeing the original contrasts. [Full results](results/loss.json).

## Does evidence use explain it?

On splits with an incorrect assigned draft, the paired rise in a reader repeating that incorrect answer was 25.88 points [24.73, 27.02]. The reader instructions stayed fixed. The advice heading, verdict and reasoning text appeared together. Among 800 groups with controlled edits, fixed advice versus no advice changed selective switching by −1.25 [−4.50, 1.88] points. It reduced all-three-correct by 4.75 [2.88, 6.62] points. Of 27 fixed-advice groups that changed only when truth changed, 11 were wrong on all three versions. The edit test separates sensitivity from correctness. It does not identify copying, and changes in salience and draft freshness matter. [Edit results](results/swaps.json.xz) · [Design](sources/stints.md).

## Decision about another month

**Yes for a narrow replication with independent references. No for expanding the router comparison on this same bank.** The useful result is a controlled test for mistaking access to a capable alternative for value from sharing the draft. A gain-based routing objective and an advantage of different models over more draws both have [close precedents](publication/precedents.md). We have an empirical methods report, with a positive action comparison and an unresolved learning comparison. It is premature to claim a general oversight algorithm.

The next credible test would choose an unaided model on development data, then hold it fixed on independently adjudicated, previously unseen questions. Randomize whether that same model sees a draft or neutral framing of the same length. Keep writer continuation and stopping in the comparison. Specify the loss of wrong versus deferred decisions in advance. Report marginal latency and monetary cost with the target serving conditions. The claim that draft content helps should weaken if the unaided or neutral control achieves the same correct yield with fewer mistakes. Decouple training cost from the cost of invoking a router. This is a proposal for fresh data. Both existing tests are closed.

The [human verification workbooks](../review_value/human/README.md) are ready for the earlier development data. There are no human results. [Prospective external validation](../review_value/frontier.md) is separately costed and unrun. No new calls or human contacts were made for either plan.
