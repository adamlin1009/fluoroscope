# When three reviewers read the same draft

[Full report, 22 pages](report/study.pdf) · [Offline explorer](report/explorer.html) · [Protocol](preregistration.md) · [Independent checks](review.md) · [Rebuild the evidence](files.md)

**Changing which draft each reader reviewed made little difference on average. Choosing which questions to review mattered on tables.** Those decisions are easy to conflate. On 156 complete TabFact questions where Qwen’s three verdicts disagreed, review gained 16 expected correct decisions over writer majority. **8.67 of those 16 came from questions where sharing and distributing had identical expected majority accuracy.** A panel can correct the writer even when regrouping the same reviews changes nothing. [Transition counts](report/tables/review_value.csv)

## What we tested

We sampled one question from each of 1,700 TabFact and 1,200 BoolQ source groups, disjoint from a 384-group pilot. We used public training splits. “Correct” means agreement with the released answer. We do not know whether the models encountered these items during pretraining.

Qwen3-8B wrote three seeded drafts per input. Llama 3.1 8B Instruct, Gemma 2 9B IT and Mistral 7B Instruct v0.3 each read the original source and every valid draft in isolated calls. In one policy all three review a uniformly chosen draft. In the other, a uniformly chosen permutation gives them one slot each. A source supplies **one** paired contrast. We integrate over all three columns and all six permutations.

![Shared and distributed assignments draw different subsets of the same grid.](report/figures/assignment.png)

Every reader sees every draft with probability one third in either policy. On a complete question the expected accuracy of each reader stays fixed exactly. Grouping changes which responses count together. This identifies a narrow intervention on recorded reviews, with the source, readers and sampled bank fixed. It leaves open the effect of actively eliciting more diverse drafts, debating or collecting independent evidence.

## The primary prediction failed

Both two-sided 95% intervals lie inside ±1 percentage point. The [declared rule](preregistration.md#estimation-and-decision-rules) excludes the target magnitude on TabFact under the source sampling assumptions. BoolQ’s direction is unresolved. There is no replicated positive direction.

| Complete grids | Distributed minus shared, pp | Helped / hurt | All-input binary-fill limits, pp |
|---|---:|---:|---:|
| [TabFact](results/tabfact.json), 1,647/1,700 | +0.142 [−0.263, +0.557] | 67 / 58 | +0.020 to +0.275 |
| [BoolQ](results/boolq.json), 1,157/1,200 | −0.029 [−0.303, +0.230] | 13 / 14 | −0.194 to +0.014 |

The last column exhausts binary fills on the observed rosters. It accounts for uncertainty about the missing votes only. The intervals in the second column use 5,000 paired whole-source resamples of complete observations. The two columns answer different questions. [Recount](report/recount.json) · [Partial identification](results/independent.json)

- **There was little room to move.** At most one reviewer switched on 1,506 complete tables and 1,127 passages. That guarantees zero assignment effect on those inputs. At least two drafts were textually identical in 1,179 and 841 cases. The remaining gains and losses partly canceled. On BoolQ even changing every sign in favor of distribution would yield only 0.691 pp on these complete grids.
- **Task mix explains part of the difference.** Assignment changed the probability of a YES majority 5.26 pp more often on tables. A symmetric decomposition attributes 3.26 pp to the frequencies of identical texts, different texts with one verdict, and conflicting verdicts. Another 2.00 pp come from movement rates within those categories. The mix varies alongside the task and prompts. This accounting cannot identify why. [Categories](report/tables/categories.csv) · [Composition](results/summary.json)
- **A useful review need not be sensitive to assignment.** Of the 156 disputed complete tables, 103 were sensitive. Those contributed 7.33 net correct decisions, versus 8.67 from the 53 with zero effect. This descriptive split uses the recorded reviews. It would be unavailable to an agent making a first-pass decision.
- **Copying remains an important control.** A literal copy of each assigned verdict would reduce distributed review to writer majority and shared review to a single writer draw. Readers contradicted 13.82% and 7.85% of assigned verdicts. Even so, the routing effect beyond that copying benchmark was only +0.304 pp [−0.314, +0.921] and +0.058 [−0.360, +0.447]. The review corrections on disputed tables rule out pure copying as a complete account of those decisions. They cannot establish faithful reasoning. [Matched contrasts](report/tables/original.csv)

## When independence hurts

The second original experiment gave each reader both bare recommendations, in separate calls. We compared one common recommendation against recommendations drawn independently, keeping the probability of an error at 0.25 for each reader. Readers retained the full source. This is a mixture of observed decisions under an artificial error process.

![Controlled recommendation error curves for both tasks, with pointwise intervals.](report/figures/advice.png)

On the 1,597 complete tables, independence **reduced** agreement by 0.599 pp [−1.063, −0.129]. On the 1,121 passages the change was −0.435 [−0.686, −0.192]. Both all-input correct-mass contrasts were negative too. [Seven settings](report/tables/controlled.csv)

When one reader echoed both recommendations and a second always answered the opposite, they canceled under sharing. A third, fixed reader then decided the case. That reader was right on 135/189 such tables and 25/32 passages. Independence could give the two switchers the same vote, overriding a correct decision. This one configuration contributed −0.951 and −0.301 pp respectively. Other response patterns could help. Llama supplied 338/345 and 120/131 of the recorded reversals. This dependence on a particular model and prompt limits any generalization. [Response classes](report/tables/advice_types.csv)

**Post-outcome identity.** For three votes coded as correctness signs, majority correctness is $1/2+(x+y+z-xyz)/4$. Individual marginals cancel. The complete-grid curve at a common advice error rate $p$ is exactly $p(1-p)[A+(1-2p)B]/N$. On questions with two switchers, add $s(-1)^r$ to $A$, where $s$ is +1 for a correct fixed reader and −1 otherwise, and $r$ counts readers who reverse both recommendations. On questions with three switchers, add $(-1)^r$ to $B$. The counts are (−23, −56) on TabFact and (−24, −4) on BoolQ. The expression reproduces every measured point. Its seven settings reuse the same responses. They are not independent replications. Real errors may vary systematically with which questions switch. [Proof and tests](reporting/algebra.py) · [Numerical evidence](report/diagnostics.json)

## Is disagreement worth paying for?

This prospective **secondary** policy came from an unsigned pilot observation. Take the verdict of Qwen’s three drafts when unanimous, review only valid disagreements and defer invalid triples. For each disputed question evaluate the exact expectation over six distributed panels. A missing required vote defers its entire assignment. The matched random policy reviews the same expected fraction of valid triples, independent of disagreement. We refit the fraction on each resample.

| Adaptive minus alternative | TabFact, pp | BoolQ, pp |
|---|---:|---:|
| Writer majority, priority secondary endpoint | +0.961 [+0.275, +1.686] | +0.444 [−0.042, +0.958] |
| Matched random review | +0.976 [+0.353, +1.630] | +0.479 [+0.009, +0.980] |
| Always distributed, all inputs | +1.118 [+0.196, +2.039] | +1.611 [+0.444, +2.847] |
| Always distributed, complete grids | +0.020 [−0.860, +0.880] | −0.403 [−1.441, +0.605] |
| Pilot-selected Gemma alone | +3.078 [+1.069, +5.088] | −0.389 [−1.833, +1.097] |

[All seven contrasts](report/tables/adaptive.csv) · [Sensitivity by denominator](report/tables/sensitivity.csv). Effects measure correct decisions per input. Secondary intervals are pointwise.

**TabFact offers the stronger evidence.** The trigger fired on 165 of 1,698 valid triples. It beat both writer majority and rate-matched random review on all inputs and matched complete grids. Against random review it used 24.2 more logical tokens per input [10.6, 39.0]. Against writer majority the extra calls returned 32.4 correct decisions per 1,000 extra calls [9.6, 56.0]. An operator who already needs three drafts has a reason to trial targeted review here.

**BoolQ does not establish that the extra review is worthwhile.** There were only 35 disputes in 1,199 valid triples. The comparison with writer majority crossed zero. The matched-random interval barely cleared zero and the matched-complete one crossed it. A post-outcome calculation holding the sample fixed puts the probability of a nonpositive lower endpoint in a fresh 5,000-draw bootstrap between 42.9% and 46.5%. This measures simulation variability. The original analysis stands. [Calculation](reporting/numerical.py)

### The hidden cost of an invalid vote

Both operational intervals clear the prespecified −0.5 pp noninferiority margin. Under the recorded workflow, selective review used **45.48% and 49.33% fewer calls** than always distributing. It returned more correct decisions per input. Yet it also produced slightly more wrong answers on both point estimates.

| Per 1,000 original inputs | Adaptive correct / wrong / deferred | Always correct / wrong / deferred |
|---|---:|---:|
| TabFact | 820.2 / 176.9 / 2.9 | 809.0 / 175.9 / 15.1 |
| BoolQ | 883.6 / 114.7 / 1.7 | 867.5 / 109.2 / 23.3 |

On unanimous triples, reviewing rescued 17.65 and 19.17 writer mistakes per 1,000 total inputs. It spoiled 18.43 and 15.28 correct answers and deferred a further 10.39 and 20.00 correct answers. Avoiding lost coverage explains almost all the additional correct table decisions and more than the passage advantage. Neither task reliably improved in accuracy conditional on answering. Conservative harm-only bounds do not independently establish noninferiority. [Transitions](report/tables/strata.csv) · [Absolute outcomes and work](report/tables/policies.csv)

Mistral accounted for all 152 failed natural reviews after repair. The [syntax check](results/mistral.json) found a single explicit verdict marker in 129 rejected retries. Both attempts ended normally in all 152. Recovering an unofficial verdict here would change the endpoint. No such changes were made. The [report](report/study.pdf) separates this issue from the successfully recovered file transfer.

## Research decision

**Keep the result as a focused methods and negative-results study.** It earns a prospective replication if the decision is whether to deploy the trigger. I would spend the next month on that replication only with a new panel, independently adjudicated cases and a way to measure actual serving cost. Additional tuning on these rosters would have little value.

The central insight for evaluation design is to benchmark **the value of reviewing** against writer decisions and a matched budget, alongside **the effect of regrouping reviews** and the cost of deferral. Testing only whether distribution beats sharing could miss a useful correction policy. Counting only correct decisions could reward avoiding malformed outputs. Choosing only expensive baselines could hide a simpler rule. One unaided Gemma had the highest observed correct yield on BoolQ. A uniformly sampled Qwen draft was only 6.86 correct decisions per 1,000 behind adaptive review on TabFact.

The most informative next comparison would preserve original free-form review and prospectively cross it with constrained final verdicts that allow explicit abstention. Measure the policy difference with and without that output failure mode. Price errors, referrals and latency separately, require a single-call baseline and keep unanimous cases in the collection. A failure to beat writer majority or matched random under a reliable interface would materially weaken the recommendation. No such follow-up ran here.

[Precedents and novelty limits](literature.md) · [Audit and remaining objections](review.md) · [Acquisition ledger](results/usage.json) · [Chronology](log.md)
