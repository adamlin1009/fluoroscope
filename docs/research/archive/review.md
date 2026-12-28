# Draft review and panel audits

[Research archive](README.md) · [Project home](../../../README.md)

These summaries preserve the results and interpretation recorded at the time. The first section covers the registered comparisons. The subsequent replays reuse existing observations. The two-task draft study used its own evaluation set.

## When should language models distrust their own consensus?

[Read the paper and appendix](../../../studies/review_or_resample/report/paper.pdf) · [Interactive article](../../../studies/review_or_resample/report/index.html) · [Tables](../../../studies/review_or_resample/report/tables.zip) · [Methods and reproduction](../../../studies/review_or_resample/publication/README.md) · [Adversarial review](../../../studies/review_or_resample/publication/review.md)

**If three drafts disagree, try asking the other models without showing them the drafts.** On 7,647 questions across five tasks, we compared drawing three more answers from the writer with sending one draft each to Llama, Gemma and Mistral. Review beat more sampling on average. We found no clear advantage over asking those three models to answer independently. Adding the anonymous draft block increased [wrong answers by 0.68 per 100 inputs](../../../studies/review_or_resample/assessment.md#what-changes-under-the-controls) and reduced deferrals.

| Paired comparison | Change in correct decisions per 100 inputs | 95% source interval |
|---|---:|---:|
| [Review vs three more samples](../../../studies/review_or_resample/assessment.md) | +1.645 | +1.370 to +1.926 |
| Same panel without drafts vs three more samples | +1.691 | +1.274 to +2.116 |
| Review vs same panel without drafts | −0.046 | −0.339 to +0.245 |
| [Selecting by predicted review value vs writer error risk](../../../studies/review_value/assessment.md) | +0.179 | −0.256 to +0.557 |

In the first three rows, only a 2–1 split triggers the extra calls. The denominator includes **all original inputs**, weighting tasks and the two writers equally. The review gain over resampling was clear for OLMo and uncertain for Qwen. Both policies used 3.545 nominal requests per input on average. [Token counts, retries and service time](../../../studies/review_or_resample/costs.md) differed.

![Per-task changes in correct yield when providing drafts and when switching from additional samples to an unaided panel.](../../../studies/review_or_resample/report/figures/shifts.png)

**Can we predict which questions deserve review?** The last row is a separate transfer test on OLMo and three tasks absent from fitting. Each policy had capacity for 10% of valid starts. Neither selected a unanimous answer, although 671 of 1,178 valid majority mistakes were unanimous. The advantage of predicting net review value remains unresolved.

We [committed the designs](../../../studies/review_or_resample/manifests/commitment.json) before acquisition and [both rankings](../../../studies/review_or_resample/predictions/forecasts.json) before reader inference. The earlier 2,900 cases served as development data. The [log](../../../studies/review_or_resample/log.md) covers failed runs, the separate 800-group evidence-edit test, [white-box checks](../../../studies/review_value/whitebox/assessment.md) and the limits of the [contribution](../../../studies/review_or_resample/publication/precedents.md).

Rebuild the PDF, 11 figures, tables, numerical citations and interactive article from public aggregates with Python 3.12, uv and Tectonic. Open the resulting `index.html` locally. Use `--without-paper` if Tectonic is unavailable. [Evaluate a new set of observations](../../../studies/review_or_resample/publication/external.md) with the same tools. Raw predictions, keys and reference records remain private.

```sh
bash studies/review_or_resample/publication/reproduce.sh --png
```

## Same explanation, opposite verdict

The near-zero change in correct answers concealed frequent reversals. For every 100 cases where the writer’s drafts split 2–1, switching from independent answers to draft review [corrected 11.10 mistakes and spoiled 13.25 correct decisions](../../../studies/draft_visibility/findings.md) on average. Fewer deferrals offset much of the loss in correct answers. The [reader instructions stayed fixed](../closeout.md#reader-prompt-correction).

An exploratory replay allowed a tighter comparison. Sometimes a writer produced the **same explanation word for word** twice, ending once in YES and once in NO. We held the question, reviewers, instructions and two other drafts fixed, then compared the recorded votes when only the final word of the third draft differed.

Across 274 source groups, the panel reversed its verdict **28.18%** of the time (95% interval 24.07–32.58%). Reversals toward the changed word outnumbered reversals against it by **23.47 percentage points** (18.82–28.44). The direction of a switch can be measured without knowing the right answer. These rare matches covered just **3.16%** of weighted draft swaps. They show how advice can move a vote, leaving open whether advice helps on typical questions.

[Matched drafts](../../../studies/draft_visibility/terminal.md) · [Estimates](../../../studies/draft_visibility/results/text_match.json) · [Wider swap comparison](../../../studies/draft_visibility/switch.md) · [Independent recount](../../../studies/draft_visibility/reviews/terminal_recount.md) · [Transition rates](../../../studies/draft_visibility/results/transitions.csv)

## Can a pairwise audit miss unanimous mistakes?

**Yes in principle. The measured effect was small and uncertain.** Two ways of assigning three drafts can give every reviewer and every pair of reviewers exactly the same distribution of responses, yet change how often all three are wrong together.

In a [worked example](../../../studies/pairwise_audit/README.md#the-experiment), every reviewer copies their draft and two of the three drafts are correct. Switching from always duplicating one draft to a lottery between sharing one draft and distributing all three raises majority accuracy from 2/3 to 8/9. Both rules are unanimous one third of the time. The fraction of unanimous answers that are wrong rises from zero to one third.

Replaying those rules on the same 7,647 questions yielded **0.286 more wrong unanimous decisions per 1,000 disputed starts** (paired 95% interval −0.624 to +1.222). The interval includes both zero and the prespecified threshold of one extra mistake. We [stopped the study](../../../studies/pairwise_audit/assessment.md). The example establishes a possibility. The replay leaves its practical importance unresolved.

[Assignment rules and proof](../../../studies/pairwise_audit/methods.md) · [Evidence including missing votes](../../../studies/pairwise_audit/evidence.md) · [One blind reviewer](../../../studies/pairwise_audit/decision.md) · [Reproduction](../../../studies/pairwise_audit/reproduction.md)

## What a lower error rate can hide

On the same **2,000 GQA questions**, a replacement panel gave **220 more correct answers and 33 more wrong answers**. Yet its error rate among the answers it gave went down. How could both be true?

In this [replay of archived model responses](../../../studies/escalation_audit/evidence.md), each three-model panel answered only when all three models agreed on a valid answer. The replacement answered more often and sent fewer questions to review. We used [exact matches to the archived references](../../../studies/escalation_audit/population.md), so even a correct paraphrase could count as a mistake.

| On the same 2,000 inputs | Original panel | Replacement |
|---|---:|---:|
| Correct automatic answers | 587 | 807 |
| Wrong automatic answers | 131 | 164 |
| Referred for review | 1,282 | 1,029 |
| Errors per 100 automatic answers | 18.25 | 16.89 |
| **Errors per 1,000 incoming questions** | **65.5** | **82.0** |

**Report mistakes per incoming question alongside accuracy and coverage.** The replacement let through **16.5 more mistakes per 1,000 inputs** (paired 95% interval +4.5 to +28.2). The apparent drop in error among automatic answers was uncertain. On GSM8K and SVAMP, the differences in mistakes per input were smaller and inconclusive. Which panel to choose depends on the costs of mistakes and referrals.

**Could we have spotted this with labels only on referrals?** With both panels recorded, the only unknowns that could change the comparison were eight questions where they gave different automatic answers. Even resolving every one in the replacement's favor left it with [14 more mistakes per 1,000](../../../studies/escalation_audit/results/identified.csv) on this batch. That is a bound on these records, separate from the sampling interval above.

**How should we compare panels?** If six calls are possible on a sampled question and disagreements can be checked, run both panels on a random sample. On all three tasks this gave [more precise estimates](../../../studies/escalation_audit/evidence.md#one-panel-per-source-versus-two-panels-on-a-sample) than running one panel on every question, under the same limit of three calls per input on average.

With a strict three-call limit, randomized assignments along a chain of [overlapping panels](../../../studies/escalation_audit/reviews/identification.md) can identify the difference if votes remain stable. There is a cost to learning this way. Mixing voters can [introduce mistakes on questions both panels would have referred](../../../studies/escalation_audit/protection.md). We decided against a live trial.

[Audit decision](../../../studies/escalation_audit/README.md) · [Counts](../../../studies/escalation_audit/results/panels.csv) · [Intervals](../../../studies/escalation_audit/results/estimates.csv) · [Statistical limits](../../../studies/escalation_audit/reviews/minimax_referee.md) · [Reproduce the replay](../../../studies/escalation_audit/reproduction.md)

## When three reviewers read the same draft

[Research report](../../../studies/draft_eval/report/study.pdf) · [Results and decision](../../../studies/draft_eval/assessment.md) · [Offline explorer](../../../studies/draft_eval/report/explorer.html) · [Protocol](../../../studies/draft_eval/preregistration.md) · [Independent checks](../../../studies/draft_eval/review.md) · [Reproduce](../../../studies/draft_eval/files.md)

**Which questions deserve review?** For 1,700 TabFact tables and 1,200 BoolQ passages, Qwen wrote three drafts per input. Llama, Gemma and Mistral each reviewed every available draft. We could then give all three readers the same draft or give them one each while holding every reader’s expected accuracy fixed on each complete question.

The predicted one-point improvement on TabFact failed. Distributing drafts changed majority agreement by **+0.14 percentage points on tables and −0.03 on passages**. Both 95% intervals include zero. In a separate test with bare recommendations and a stipulated 25% error rate, independent errors actually lowered majority agreement on both tasks.

![Paired effects on reference agreement for distributing drafts and directing review to disagreements.](../../../studies/draft_eval/report/figures/contrasts.png)

The more promising result came from a [prospective secondary test](../../../studies/draft_eval/report/tables/adaptive.csv). Review only when the three drafts disagree. Compared with accepting their majority, this produced **9.6 more correct decisions per 1,000 tables** (95% interval 2.7 to 16.9). The corresponding gain on passages was inconclusive. Against always reviewing, the policy saved 45–49% of calls, but much of its advantage came from [fewer deferrals](../../../studies/draft_eval/results/mistral.json). It did not reliably reduce errors. A single unaided Gemma had the best observed correct yield on passages.

Rebuild the report, interactive results, six figures and tables from the public aggregate evidence with Python 3.12 and uv. Open the [HTML file](../../../studies/draft_eval/report/explorer.html) locally next to the report. Raw responses and reference records stay private.

```sh
bash studies/draft_eval/reproduce.sh
```
