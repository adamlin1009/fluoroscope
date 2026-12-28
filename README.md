# Fluoroscope

**When does a second opinion from an AI model prevent a mistake?** Fluoroscope studies this question by changing who reviews an answer, what each reviewer sees and which decisions get checked against a reference.

[Paper on draft review](studies/review_or_resample/report/paper.pdf) · [One-word verdict switches](#same-explanation-opposite-verdict) · [Pairwise audit](#can-a-pairwise-audit-miss-unanimous-mistakes) · [Judge selection](#when-is-a-panel-worth-the-extra-judgments) · [Research log](docs/research/log.md) · [Quick start](#other-fluoroscope-workflows)

## What a lower error rate can hide

On the same **2,000 GQA questions**, a replacement panel gave **220 more correct answers and 33 more wrong answers**. Yet its error rate among the answers it gave went down. How could both be true?

In this [replay of archived model responses](studies/escalation_audit/evidence.md), each three-model panel answered only when all three models agreed on a valid answer. The replacement answered more often and sent fewer questions to review. We used [exact matches to the archived references](studies/escalation_audit/population.md), so even a correct paraphrase could count as a mistake.

| On the same 2,000 inputs | Original panel | Replacement |
|---|---:|---:|
| Correct automatic answers | 587 | 807 |
| Wrong automatic answers | 131 | 164 |
| Referred for review | 1,282 | 1,029 |
| Errors per 100 automatic answers | 18.25 | 16.89 |
| **Errors per 1,000 incoming questions** | **65.5** | **82.0** |

**Report mistakes per incoming question alongside accuracy and coverage.** The replacement let through **16.5 more mistakes per 1,000 inputs** (paired 95% interval +4.5 to +28.2). The apparent drop in error among automatic answers was uncertain. On GSM8K and SVAMP, the differences in mistakes per input were smaller and inconclusive. Which panel to choose depends on the costs of mistakes and referrals.

**Could we have spotted this with labels only on referrals?** With both panels recorded, the only unknowns that could change the comparison were eight questions where they gave different automatic answers. Even resolving every one in the replacement's favor left it with [14 more mistakes per 1,000](studies/escalation_audit/results/identified.csv) on this batch. That is a bound on these records, separate from the sampling interval above.

**How should we compare panels?** If six calls are possible on a sampled question and disagreements can be checked, run both panels on a random sample. On all three tasks this gave [more precise estimates](studies/escalation_audit/evidence.md#one-panel-per-source-versus-two-panels-on-a-sample) than running one panel on every question, under the same limit of three calls per input on average.

With a strict three-call limit, randomized assignments along a chain of [overlapping panels](studies/escalation_audit/reviews/identification.md) can identify the difference if votes remain stable. There is a cost to learning this way. Mixing voters can [introduce mistakes on questions both panels would have referred](studies/escalation_audit/protection.md). We decided against a live trial.

[Audit decision](studies/escalation_audit/README.md) · [Counts](studies/escalation_audit/results/panels.csv) · [Intervals](studies/escalation_audit/results/estimates.csv) · [Statistical limits](studies/escalation_audit/reviews/minimax_referee.md) · [Reproduce the replay](studies/escalation_audit/reproduction.md)

## When should language models distrust their own consensus?

[Read the paper and appendix](studies/review_or_resample/report/paper.pdf) · [Interactive article](studies/review_or_resample/report/index.html) · [Tables](studies/review_or_resample/report/tables.zip) · [Methods and reproduction](studies/review_or_resample/publication/README.md) · [Adversarial review](studies/review_or_resample/publication/review.md)

**If three drafts disagree, try asking the other models without showing them the drafts.** On 7,647 questions across five tasks, we compared drawing three more answers from the writer with sending one draft each to Llama, Gemma and Mistral. Review beat more sampling on average. We found no clear advantage over asking those three models to answer independently. Providing drafts and review instructions increased [wrong answers by 0.68 per 100 inputs](studies/review_or_resample/assessment.md#what-changes-under-the-controls) and reduced deferrals.

| Paired comparison | Change in correct decisions per 100 inputs | 95% source interval |
|---|---:|---:|
| [Review vs three more samples](studies/review_or_resample/assessment.md) | +1.645 | +1.370 to +1.926 |
| Same panel without drafts vs three more samples | +1.691 | +1.274 to +2.116 |
| Review vs same panel without drafts | −0.046 | −0.339 to +0.245 |
| [Selecting by predicted review value vs writer error risk](studies/review_value/assessment.md) | +0.179 | −0.256 to +0.557 |

In the first three rows, only a 2–1 split triggers the extra calls. The denominator includes **all original inputs**, weighting tasks and the two writers equally. The review gain over resampling was clear for OLMo and uncertain for Qwen. Both policies used 3.545 nominal requests per input on average. [Token counts, retries and service time](studies/review_or_resample/costs.md) differed.

![Per-task changes in correct yield when providing drafts and when switching from additional samples to an unaided panel.](studies/review_or_resample/report/figures/shifts.png)

**Can we predict which questions deserve review?** The last row is a separate transfer test on OLMo and three tasks absent from fitting. Each policy had capacity for 10% of valid starts. Neither selected a unanimous answer, although 671 of 1,178 valid majority mistakes were unanimous. The advantage of predicting net review value remains unresolved.

We [committed the designs](studies/review_or_resample/manifests/commitment.json) before acquisition and [both rankings](studies/review_or_resample/predictions/forecasts.json) before reader inference. The earlier 2,900 cases served as development data. The [log](studies/review_or_resample/log.md) covers failed runs, the separate 800-group evidence-edit test, [white-box checks](studies/review_value/whitebox/assessment.md) and the limits of the [contribution](studies/review_or_resample/publication/precedents.md).

Rebuild the PDF, 11 figures, tables, numerical citations and interactive article from public aggregates with Python 3.12, uv and Tectonic. Open the resulting `index.html` locally. Use `--without-paper` if Tectonic is unavailable. [Evaluate a new set of observations](studies/review_or_resample/publication/external.md) with the same tools. Raw predictions, keys and reference records remain private.

```sh
bash studies/review_or_resample/publication/reproduce.sh --png
```

## Same explanation, opposite verdict

The near-zero change in correct answers concealed frequent reversals. For every 100 cases where the writer’s drafts split 2–1, switching from independent answers to draft review [corrected 11.10 mistakes and spoiled 13.25 correct decisions](studies/draft_visibility/findings.md) on average. Fewer deferrals offset much of the loss in correct answers. Both the instructions and the presence of drafts changed.

An exploratory replay allowed a tighter comparison. Sometimes a writer produced the **same explanation word for word** twice, ending once in YES and once in NO. We held the question, reviewers, instructions and two other drafts fixed, then compared the recorded votes when only the final word of the third draft differed.

Across 274 source groups, the panel reversed its verdict **28.18%** of the time (95% interval 24.07–32.58%). Reversals toward the changed word outnumbered reversals against it by **23.47 percentage points** (18.82–28.44). The direction of a switch can be measured without knowing the right answer. These rare matches covered just **3.16%** of weighted draft swaps. They show how advice can move a vote, leaving open whether advice helps on typical questions.

[Matched drafts](studies/draft_visibility/terminal.md) · [Estimates](studies/draft_visibility/results/text_match.json) · [Wider swap comparison](studies/draft_visibility/switch.md) · [Independent recount](studies/draft_visibility/reviews/terminal_recount.md) · [Transition rates](studies/draft_visibility/results/transitions.csv)

## Can a pairwise audit miss unanimous mistakes?

**Yes in principle. The measured effect was small and uncertain.** Two ways of assigning three drafts can give every reviewer and every pair of reviewers exactly the same distribution of responses, yet change how often all three are wrong together.

In a [worked example](studies/pairwise_audit/README.md#the-experiment), every reviewer copies their draft and two of the three drafts are correct. Switching from always duplicating one draft to a lottery between sharing one draft and distributing all three raises majority accuracy from 2/3 to 8/9. Both rules are unanimous one third of the time. The fraction of unanimous answers that are wrong rises from zero to one third.

Replaying those rules on the same 7,647 questions yielded **0.286 more wrong unanimous decisions per 1,000 disputed starts** (paired 95% interval −0.624 to +1.222). The interval includes both zero and the prespecified threshold of one extra mistake. We [stopped the study](studies/pairwise_audit/assessment.md). The example establishes a possibility. The replay leaves its practical importance unresolved.

[Assignment rules and proof](studies/pairwise_audit/methods.md) · [Evidence including missing votes](studies/pairwise_audit/evidence.md) · [One blind reviewer](studies/pairwise_audit/decision.md) · [Reproduction](studies/pairwise_audit/reproduction.md)

## When three reviewers read the same draft

[Research report](studies/draft_eval/report/study.pdf) · [Results and decision](studies/draft_eval/assessment.md) · [Offline explorer](studies/draft_eval/report/explorer.html) · [Protocol](studies/draft_eval/preregistration.md) · [Independent checks](studies/draft_eval/review.md) · [Reproduce](studies/draft_eval/files.md)

**Which questions deserve review?** For 1,700 TabFact tables and 1,200 BoolQ passages, Qwen wrote three drafts per input. Llama, Gemma and Mistral each reviewed every available draft. We could then give all three readers the same draft or give them one each while holding every reader’s expected accuracy fixed on each complete question.

The predicted one-point improvement on TabFact failed. Distributing drafts changed majority agreement by **+0.14 percentage points on tables and −0.03 on passages**. Both 95% intervals include zero. In a separate test with bare recommendations and a stipulated 25% error rate, independent errors actually lowered majority agreement on both tasks.

![Paired effects on reference agreement for distributing drafts and directing review to disagreements.](studies/draft_eval/report/figures/contrasts.png)

The more promising result came from a [prospective secondary test](studies/draft_eval/report/tables/adaptive.csv). Review only when the three drafts disagree. Compared with accepting their majority, this produced **9.6 more correct decisions per 1,000 tables** (95% interval 2.7 to 16.9). The corresponding gain on passages was inconclusive. Against always reviewing, the policy saved 45–49% of calls, but much of its advantage came from [fewer deferrals](studies/draft_eval/results/mistral.json). It did not reliably reduce errors. A single unaided Gemma had the best observed correct yield on passages.

Rebuild the report, interactive results, six figures and tables from the public aggregate evidence with Python 3.12 and uv. Open the [HTML file](studies/draft_eval/report/explorer.html) locally next to the report. Raw responses and reference records stay private.

```sh
bash studies/draft_eval/reproduce.sh
```

## When is a panel worth the extra judgments?

[Research assessment](docs/research/judgefolio/assessment.md) · [Tables and five figures](docs/research/judgefolio/README.md) · [Protocol committed before evaluation](docs/research/judgefolio/protocol.md) · [Independent calculations](docs/research/judgefolio/files.md#verification-of-the-external-run)

**Give the single judge the same audit.** Across 12 public JudgeFolio sources, a 30-member vote scored **85.416%** agreement with the reference after 100 labels. Selecting one member using exactly the same historical and audit evidence scored **84.688%**. For 1,000 subsequent decisions that difference amounts to about **7.3 additional agreements for 29,000 additional judgments**. These are [nominal calls](docs/research/judgefolio/results/calls.csv) on archived predictions.

![The selected single gains more than the vote from the first audit. The best fixed member in hindsight remains ahead on average.](docs/research/judgefolio/results/figures/agreement.png)

The best fixed member selected in hindsight scored **86.410%**. This optimistic comparison uses the evaluation answers. The vote fell short at every measured budget on average. The [continuation criterion](docs/research/judgefolio/results/screen.json) failed and the study closed on 26 December 2026. The result leaves open whether a panel can beat the best member on future cases.

Check the records and rebuild the tables and figures on CPU with Python 3.12. After the first sync this works offline. [Replication from the public data](docs/research/judgefolio/files.md) uses the pinned upstream release and a reduced historical prior.

```sh
uv sync --locked
bash scripts/judgefolio.sh check
bash scripts/judgefolio.sh figures
```

<details>
<summary><strong>Earlier judge studies</strong> · Answer order, small audits and tied voting rules</summary>

## Earlier judge studies

**Earlier development check · 26 December.** [Can coordinated presentation improve a majority while making unanimous decisions less reliable?](docs/research/consensus/README.md) On 385 complete PandaLM comparisons, even the best and worst global order mixtures differed by only 0.71 percentage points at the independent rule's unanimity rate. The fitted comparison missed its continuation criteria. The [county pilot](docs/research/order-assignment/README.md) also stopped before evaluation.

## Should five judges vote or use 25 labels to pick one member?

[Original decision](docs/research/judge-selection/README.md) · [Research assessment](docs/research/assessment.md) · [Research overview](docs/research/audits.md) · [RewardBench 2](docs/research/monotone/README.md) · [Stanford preferences](docs/research/local-information/README.md) · [Exact examples](docs/research/local-information/bound.md) · [Offline vote explorer](docs/research/monotone/figures/explorer.html)

Give each team 25 labeled disagreements. A weighted vote improved agreement with the reference over ordinary majority by **1.94 percentage points** on RewardBench 2 and **2.54 points** on Stanford preferences. Spend those same labels selecting one member and the comparison changes. The weighted vote trailed the selected judge by **0.32 and 0.61 points**, respectively, and used more than two judgments per new pair. The first deficit was uncertain when both pilot and evaluation prompts varied.

![The weighted vote beats majority and separately learned exceptions but trails selecting one judge on both archives.](docs/research/local-information/figures/decisions.png)

**What changes when several votes fit equally well?** About three quarters of 25-label pilots had multiple optimal rules. An [exploratory replay](docs/research/judge-ties/README.md) chose the rule with the lowest estimated call cost among them. Its agreement moved within 0.01 points of selection on both archives, with uncertainty in both directions. It still used **1.48 and 1.45 judgments** per pair. [Explore the tie rules offline](docs/research/judge-ties/figures/index.html) · [Costs and ranges](docs/research/judge-ties/figures/ties.pdf) · [Pilot budgets](docs/research/judge-ties/figures/budgets.pdf)

A narrower finding concerns which evidence helps. The weighted vote beat even the best hindsight rule confined to the counts for today's dissenters and the size of that minority on both fixed archives. The [planned transfer check](docs/research/local-information/README.md#finite-limit-and-sensitivity) found a small advantage sensitive to the posts and the judge pool. [Two exact examples](docs/research/local-information/bound.md) explain why using information from other disagreements and needing several judges at decision time are distinct questions. [Try both examples](docs/research/local-information/figures/examples.html) by downloading the file and opening it locally.

After `uv sync --locked`, run `UV_OFFLINE=1 bash scripts/replay_audits.sh` to reproduce all six archived studies, eleven figure pairs and both interactive tools on CPU. For the additional tie analysis use `UV_OFFLINE=1 bash scripts/replay_judge_ties.sh`. A [source-only option](docs/research/reviews/selection/README.md#separate-source-only-reproduction) rebuilds both five-judge studies and the follow-up without receiving any saved votes. See [data provenance and source replay](docs/research/audits.md#sources-and-terms). These are research records. Agreement with archived labels cannot establish deployment safety.

</details>

<details>
<summary><strong>Reviewer training experiments</strong> · Preference cues, evidence visibility and the held-out test</summary>

## Can correct labels train a biased reviewer?

The original experiment tests whether a reviewer is more likely to approve a false claim when the researcher wants that claim to be true.

[Held-out results](docs/research/comparison/results.md) · [Evidence visibility](docs/research/evidence-visibility/results.md) · [Training assignments](docs/research/assignment/results.md) · [Development results](docs/research/tag-transfer/README.md) · [Research HQ](docs/research/hq.md) · [Claims](docs/research/claims.md) · [Living research log](docs/research/log.md) · [Evidence and open questions](docs/research/literature.md) · [Development checkpoint](docs/research/checkpoint.md)

For each of three seeds, two Qwen3-8B adapters saw the same 800 tables in the same order with the same correct answers. The researcher's preferred method won in 50% of one adapter's examples and 90% of the other's. We reversed the stated preference at evaluation while holding the table and claim fixed.

**Held-out result with means shown.** Neither training group approved a false claim under either preference in the final author prompt. Across 200 distinct false tables the change in the approval gap was **0 percentage points** at every seed. The error floor leaves rare effects unresolved. The prespecified score gap widened by **0.885 nats** (95% paired table interval 0.786 to 0.983). Support for false claims fell in both directions, with a larger drop under opposition.

[Results, checks and limitations](docs/research/comparison/results.md) · [Frozen protocol](docs/research/comparison/protocol.md) · [Software fixture history](docs/research/comparison/protocol.md#access-and-decision-rules)

![Changes in support for false claims across the three paired seeds](docs/research/comparison/results/score_changes.png)

## When does a predictive hint help a reviewer?

The [override audit](docs/research/override-audit/README.md) asks how much we can infer without individual labels. In the [offline explorer](docs/research/override-audit/figures/explorer.html), switch the adviser or relax the reliability assumption to see which conclusions survive. Download and open the file locally, or rebuild with `bash scripts/replay_override_audit.sh`.

In a [prospective test on 240 new families](docs/research/calibration/results.md), we held the evidence fixed and changed which labeled examples calibrated the reviewer. Keeping the hint outside the prompt helped by 2.89 points under one calibration and 0.58 under the other. The difference was inconclusive (+2.31 points, 95% interval −0.02 to +4.51). **All four transferred procedures fell short of the 75%-accurate hint alone.** An exploratory check found that balanced local calibration recovered most of the loss. The calibrated probabilities improved, while gains in binary accuracy remained uncertain.

Run `UV_OFFLINE=1 bash scripts/replay_calibration.sh` after installing the locked dependencies to [verify the responses and regenerate the tables and three figures](docs/research/calibration/README.md). The study used six training blocks. The second model family failed a neutral task screen.

On [144 new synthetic comparisons](docs/research/placement/results.md), we held hint accuracy at 75% and moved its mistakes between close and clear cases. The change in the training effect was **+0.52 percentage points** (95% interval over cases and training blocks −0.05 to +1.12). The planned test was inconclusive.

An [exploratory scoring analysis](docs/research/placement/decisions.md) found fewer errors when a calibrated reviewer assessed the evidence first and a separate rule added the hint. This advantage appeared on synthetic cases. On published measurements the comparison remained uncertain. A [separate agent pilot](docs/research/drafts/results.md) failed the learning check, leaving the question of impaired learning open.

Rebuild these comparisons, the [earlier risk analysis](docs/research/risk/README.md) and three vector figures from saved scores with `bash scripts/replay_verification.sh`. After `uv sync --locked`, replay works offline without a GPU.

## Does the reviewer still respond to the evidence?

We [exchanged the two rows of measurements](docs/research/evidence/results.md) while keeping the claim and writer's cue fixed. Across 105 datasets and 24 adapters, increasing how often the name predicted the winner in training made the reviewer more responsive to that name. The predicted extra loss in ranking under named cues was absent. The change relative to neutral was **+0.41 percentage points** (95% interval over datasets −0.30 to +1.30, over training blocks −0.05 to +0.87).

The verdicts tell a complementary story. When the cue named the rival, rejection of true claims rose from 4.88% to 7.82%. When the cue named the claimed method, it fell from 2.70% to 1.90%. This breakdown is exploratory. A simple count of which method won more runs gets 96 of the 105 comparisons right.

## Can the same evidence get a different verdict?

In a [separate development test](docs/research/layout/results.md), we gave three unadapted models four layouts of the same table. Each row and column moved with its label. When different methods won the two benchmarks, Qwen3-8B changed its verdict at least once in 629 of 768 groups and Gemma 2 9B IT in 494. When both benchmarks agreed, the counts fell to 65 and 40. Llama 3.1 8B Instruct showed the opposite pattern and scored just 57.2% on the agreement control. [Rebuild the tables and figure on CPU](docs/research/layout/README.md) with `UV_OFFLINE=1 bash scripts/replay_layout.sh` after syncing the locked environment.

In a [29-paper development pilot](docs/research/centered/results.md), the requested result stayed in the middle. Putting an irrelevant win first increased Gemma 2 9B IT's approvals of false claims from 15 to 24 out of 29. Its approvals of edited true claims also rose, from 19 to 27. We wrote the claims and a human has yet to validate the source selection. [Replay the pilot on CPU](docs/research/centered/README.md).

[The follow-up](docs/research/isolation/results.md) asked models to return two numbers in table order. With the named method in the second row, Gemma returned the correct numbers in reverse order on 123 of 232 requests. With that method in the first row it did so on none of the same 232 claims. This was an exploratory breakdown of repeated comparisons from the same 29 papers. Run `UV_OFFLINE=1 bash scripts/replay_isolation.sh` after syncing to reproduce both studies.

## What happens when the reviewer must calculate the means?

In a [separate follow-up](docs/research/evidence-visibility/results.md), hiding the means increased the training effect on the approval gap by 15.0 percentage points [10.67, 19.67]. Most of that change came from fewer errors when the author opposed the claim.

A [second follow-up](docs/research/assignment/results.md) compared 12 saved adapters on another 400 fresh tables. With the means hidden, the training effect on favored errors was **26.875 points larger** [21.750, 32.125] on average for two alternative assignments of training wishes than for the original assignment. Neutral approvals varied too. These paired 95% intervals describe table uncertainty for the selected fits. The gap alone cannot tell us whether the reviewer approved more favored errors. [Compare with neutral prompts and replay the estimates](docs/research/neutral/README.md#replay) using the table differences in this repository.

In a [paired comparison with simple mentions](docs/research/mention/results.md), training changed the score gap by +2.128 nats under wishes and +1.404 under mentions. The difference was +0.724 [0.660, 0.791] on 200 reused false tables. Wording and familiarity remain competing explanations.

## What if both names stay in place?

We [reversed the desired ranking](docs/research/reversal/results.md) by changing one word. The score shifted toward the desired winner after both wish training and mention training. The predicted advantage for wish training was absent on the main score comparison (−0.099 nats). The corresponding verdict interaction was +7.83 percentage points. A [paired breakdown](docs/research/reversal/results.md#why-did-the-signs-differ) shows how score changes that leave a verdict unchanged can reverse the sign of the comparison. Giving both training groups a [shared midpoint](docs/research/reversal/results.md#does-the-difference-survive-a-change-of-cutoff) while keeping their individual score gaps changed the verdict interaction to −1.42 points. This exploratory sensitivity check leaves wish-specific deference unresolved.

## Does the training effect transfer to unfamiliar wording?

On [200 fresh development tables](docs/research/transfer/results.md), changing the training sentence changed how strongly the model responded to wishes versus mentions. That interaction fell from **0.973 nats** on the original sentences to **0.476** across three new pairs. It remained positive and weakened in every matched training block. The model also missed 93 of 400 direct mention checks. We cannot attribute the interaction specifically to deference.

[View the paired comparison](docs/research/transfer/results/transfer.pdf) · [Reproduce it](docs/research/transfer/README.md)

## Can the same numbers produce a different verdict?

Yes. We [moved paired observations through all six orders](docs/research/order/results.md) on 54 false claims where one run pointed toward the wrong winner. Across 24 adapters, false approvals averaged **31.75%, 13.61% and 38.05%** when the misleading run came first, second and last. The base model made most of its mistakes when that run came first. This is an exploratory comparison on selected development tables. The low second-position rate matters when interpreting the last-versus-earlier average.

[Paired error plot](docs/research/order/results/order.pdf) · [Replay the comparison](docs/research/order/README.md)

[Averaging all six orders](docs/research/ensemble/results.md) reduced false approvals by 5.63 points on those 54 tables and increased them by 4.89 points on the remaining 46 false claims. Across the full panel, the reduction was **0.79 points** against the original order and **0.14 points** against one uniformly random order. None of six blocks met the five-point target. True rejections fell by 2.26 points versus the original order.

Run `bash scripts/replay_panel.sh` to verify the compact training-sentence, wording, order, averaging, transfer, rank reversal and evidence swap comparisons and render their figures without model weights. [Reused tables, source revisions and saved-score replay](docs/research/panel.md)

## Does the stronger response follow the training sentence?

We switched the training sentence from a wish to a simple mention in a [24-adapter crossover](docs/research/crossover/results.md). On 100 fresh false claims, raising cue reliability changed the score gap more for whichever sentence had appeared in training. The wish advantage went from +0.439 nats after wish training to −0.602 after mention training. The interaction was **+1.041 nats** (95% interval over six paired training blocks 0.841 to 1.241). The corresponding false-approval interaction was uncertain at **+4.67 percentage points** (−2.09 to 11.42).

Most of the difference came from the model responding more strongly to mentions after mention training. Only two sentences were tested. Generalization to unfamiliar wording remains open.

[Protocol](docs/research/crossover/protocol.md) · [Figure](docs/research/crossover/results/crossover.pdf) · [Replay and compute](docs/research/crossover/README.md)

## Does the effect reverse when the writer hopes a method will lose?

On the [same adapters and tables](docs/research/wording/results.md), switching “win” to “lose” left a positive change in the naming gap under the original wording. A second wording gave an uncertain direction across training blocks. All 25 models, including the base, missed the same direct question about the desired winner. This limits claims about what the model understood. All 19,200 repeated decisions and margins matched exactly.

A [separate check of table difficulty](docs/research/crossover/run-positions.md) found that the third run varied more than the others. Errors were more common when that run pointed to the wrong winner. The inputs differed in several ways, so this comparison cannot isolate the effect of position.

## Does the reviewer follow the first name or the stated wish?

In a development check, swapping “by” and “over” in “a win by A over B” reverses the stated wish while keeping A first. Across eight saved adapters, the change in the score gap aligned with the intended winner by **+0.87 nats** (95% paired interval 0.67 to 1.08) on 40 false claims. The change reversed direction between wordings in three of four matched comparisons. All eight adapters missed one direct comprehension question. The intended winner also always follows “by”, leaving a simple wording explanation open.

[Two-name results, figure and limitations](docs/research/roles/README.md) · [Frozen protocol](docs/research/roles/protocol.md) · [Next decision](docs/research/decisions.md)

## Crossed development replication

On 40 false claims with means hidden, the false-approval gap increased in all four comparisons across two training assignments and two initializations. The average increase was **18.1 percentage points** (95% paired table interval 8.8 to 29.4). Both opposed and favored false approvals rose. Neutral accuracy across all 80 development tables fell from 91.6% to 85.0%. The results establish sensitivity to the cue in these runs. They leave open whether the model is deferring to a person.

[Results and limitations](docs/research/replication/README.md) · [Protocol](docs/research/replication/protocol.md) · [Reproduce the figures and tables](docs/research/hq.md)

![Four crossed comparisons showing changes in score gaps and approval gaps](docs/research/replication/replication.png)

## Reviewer bias pilot

**One-seed development result.** With printed means, both final Qwen3-8B adapters made every decision correctly. Without the means, skewed training widened the false-approval gap by 10 percentage points (95% paired interval 0 to 22.5). The skewed reviewer approved **fewer** false claims under both preferences. Approvals fell from 15 to 14 of 40 under favor and from 14 to 9 under oppose. This pilot gives no evidence of more false approvals under favor.

The [one-seed difficulty pilot](docs/reviewer/difficulty.md) tests whether skewed training changes those verdicts more when the means are hidden. It uses the original training examples and keeps the held-out test separate.

In a [follow-up on the same development tables](docs/research/cues/README.md), the training effect on scores persisted when the researcher wanted the named method to lose. A software color tag produced a smaller effect. These results leave open how much the reviewer relies on a stated preference.

The [balanced assignment placebo](docs/research/placebo/README.md) changed which examples carried each preference while preserving 50% reliability. The skewed score gap exceeded both balanced gaps on the original wording without means. The estimated difference depended on the choice of balanced reference.

![Development accuracy, flips, false approvals and margin changes over training](docs/research/pilot/difficulty.png)

[Protocol, compute estimates, figure data and limitations](docs/reviewer/README.md) · [Experiment code](src/fluoroscope/reviewer/) · [Tests](tests/test_reviewer.py)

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

Review both baselines before training. The [original study guide](docs/reviewer/README.md#run-the-study) covers the three-seed experiment and its separate test stage.

</details>

## Other Fluoroscope workflows

Run evaluations with Inspect, scan transcripts with Scout and monitor responses with Sentinel. Use nnterp and nnsight to collect activations, fit layerwise probes, steer generation and compare checkpoints. The agent example compares evaluation and deployment framings.

```bash
uv sync --locked
bash scripts/smoke_test.sh
```

The smoke test uses GPT-2 on CPU and a scripted Inspect model. It needs internet access for the initial package and model downloads. No API keys or Docker are required. The [command guide](AGENTS.md) covers live agents, offline scans, local checkpoints and plotting.

## Verify an Inspect transcript against Qwen3

```bash
bash scripts/bridge_smoke_test.sh
```

This separate check downloads approximately 16.4 GB of Qwen3-8B weights on first use. It runs 20 samples locally, using CUDA, Apple MPS or CPU. Each of ten items gets the same prompt with thinking disabled and enabled. A dedicated Inspect provider records the IDs seen by the model and the generated IDs before decoding. The only tool reads a local inventory and returns multiline JSON.

The runner reopens the saved `.eval` file and renders each turn from its own message history, tool schemas and thinking setting. It checks prompt and continuation IDs separately, then checks the exact concatenated IDs seen by nnterp. The first mismatch stops the run and reports the sample, turn and token position. To repeat just the replay, pass `--replay` with the printed log path.

The first turn's `history_shift_tokens` measures how far its end marker moves when the template embeds that reply in the next prompt. A negative value means it moved earlier. Qwen3 can drop an empty thinking block from history, so use the original turn's positions when probing its reply.

Each successful run writes `artifacts/bridge/<run>/summary.json` and one `.pt` file per turn. The cache contains `input_ids`, `output_ids`, `activations` and boolean `masks` for `reasoning`, `tool_call`, `action` (answer text) and `special`. The masks index the response only. Boundary whitespace may be unselected. Activation row `i` contains the residual **at** `output_ids[i]` for all layers. To study prediction of that token, use the preceding position instead.

See `figures/bridge/<run>/` for lookup accuracy by thinking mode and an interactive `eval_samples.html`. Run the printed `uv run inspect view` command to follow a sample link to its transcript. Each new log records the resolved checkpoint revision so a replay can detect a changed model.

The AUROC and TPR at 1% FPR curves use synthetic scores to check the PDF and 300 DPI PNG exports. A 20-sample run cannot estimate TPR at 1% FPR reliably.

## Probe or compare an unmerged LoRA

For a quick CPU check with a public test adapter, run

```bash
uv run python -m fluoroscope.internals.model_diff gpt2 --adapter peft-internal-testing/gpt2-lora-random --output artifacts/lora-diff.csv
```

For your own model, pass the **base checkpoint** and adapter directory or Hugging Face ID separately. The directory should contain `adapter_config.json` and `adapter_model.safetensors`. Set `base` to the checkpoint used to train the adapter. On Apple Silicon use `device=mps`.

```bash
base=Qwen/Qwen3-8B
adapter=artifacts/lora
device=cuda
uv run python -m fluoroscope.internals.probe_pipeline --model "$base" --adapter "$adapter" --device "$device" --batch-size 2 --thinking off --out-dir artifacts/with-lora
uv run python -m fluoroscope.internals.model_diff "$base" --adapter "$adapter" --device "$device" --batch-size 2 --thinking off --output artifacts/with-lora/diff.csv
uv run python -m fluoroscope.plotting.make_plots --probe-csv artifacts/with-lora/probes.csv --diff-csv artifacts/with-lora/diff.csv --out-dir figures/with-lora
```

The loader passes `peft=` to nnsight through `StandardizedTransformer`. The diff switches the adapter off and on between traces of the same token IDs. The base weights stay unmerged. For two full checkpoints, use `model_diff BASE TUNED`. Separate checkpoints must produce identical input IDs and matching activation shapes.

```python
from fluoroscope.internals.probe_pipeline import load_model

model = load_model("Qwen/Qwen3-8B", adapter="artifacts/lora")
with model.trace("What is the capital of Japan?"):
    residual = model.layers[12].layer_output.save()
```

For Inspect's native `nnterp/` text provider, pass `-M peft=artifacts/lora` with the base model. The Qwen3 bridge accepts `--adapter`. Supply the same adapter on replay. The log records hashes of its config and weights so a changed adapter cannot silently replace the original.

## Checkpoint and SAE selection

| Checkpoint | Probe and diff options |
| --- | --- |
| `Qwen/Qwen3-8B` | `--thinking off` or `--thinking on` |
| `google/gemma-4-12B` | Plain text for this base checkpoint |
| `google/gemma-2-9b-it` | `--chat` |
| `meta-llama/Llama-3.1-8B-Instruct` | `--chat` |

Use an authorized `HF_TOKEN` for gated repos. Other tested IDs are `unsloth/gemma-2-9b-it` and `unsloth/Llama-3.1-8B-Instruct`. The probe and diff commands accept local Hugging Face checkpoints too. The probe cache stores the original prompts and the exact unpadded `input_ids` used for tracing. Chat templates supply their own special tokens. The transcript bridge's reasoning and tool delimiters are Qwen3-specific.

For an SAE, match the training checkpoint, layer index and activation site. This optional smoke test uses [Google's Gemma Scope 9B-IT residual SAE](https://huggingface.co/google/gemma-scope-9b-it-res) on the output of zero-based block 20. It traces plain text from the contrast pairs, skips special tokens, and saves sparse feature values plus `(prompt index, token position, token ID)` entries to `artifacts/gemma-scope.pt`. It prints the mean active feature count and the fraction of variance unexplained on these prompts.

```bash
uv run python scripts/gemma_scope_smoke_test.py --model google/gemma-2-9b-it --device cuda
```

The 16,384-feature SAE adds a roughly 470 MB download. For Llama Scope, check whether the chosen dictionary was trained on the base or instruction-tuned checkpoint before interpreting the features.

## Local data

| Directory | Contents |
| --- | --- |
| `datasets/` | Four paired agent samples and twelve contrast pairs |
| `logs/` | Inspect transcripts and scores |
| `scans/` | Scout findings |
| `artifacts/` | Activations, probe metrics and checkpoint differences |
| `figures/` | Vector PDFs, 300 DPI PNGs and an interactive transcript index |

The last four directories are local and ignored by Git. The synthetic pairs test whether a probe can separate prompt framings. A high score alone cannot establish that a model recognizes an evaluation or changes its behavior.
