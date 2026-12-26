# Research assessment · 26 December 2026 UTC

**After the external evaluation.** [JudgeFolio](judgefolio/assessment.md) answered the practical question for these 12 sources. The 30-member vote gained 0.728 pp over a history-matched single at 100 labels, requiring 29 additional judgments per decision. The extra labels improved selection faster than voting from history alone. The vote lost to the best fixed member in hindsight at every measured budget on average. The [primary test](judgefolio/results/screen.json) failed and the study is closed.

**Recommendation.** When comparing voting methods, give a single member the same audit and history at every budget. The useful contribution here is a reproducible measurement of how that changes the answer. [Existing work](judgefolio/related.md), anonymous judges and the gap between agreement and actual correctness limit the novelty and scope. No additional month on this protocol.

## Before the external assessment

**Updated direction after independent review.** [Judge selection](judge-selection/README.md) is the single active question. [Saved refits](judge-selection/evidence.md) give a reason to distinguish the effect of an audit from the effect of extra calls. The [source inventory](judge-selection/source.md) bounds what an external check can establish. The earlier assessment below records why two preference archives alone cannot justify a month of work.

## Before the direction review

**Earlier decision.** Close the [archive sequence](local-information/plan.md#sensitivity-and-stopping) and prioritize external reproduction. Four independent AI reviewers proposed checks on the tie rule, pilot size and strength of the judges. The [reanalysis](judge-ties/README.md) found that the practical comparison depends on the tie rule. The original choice favors a panel over any single member with equal pilot accuracy. Allowing tied singles and choosing cheaper panels removes most of the observed deficit. The new estimates do not justify the extra calls over selection. [Review and responses](reviews/selection/README.md) · [Reproduction package](reviews/selection/extended.md) · [Logical examples](local-information/figures/examples.html). Paper preparation remains deferred.

**Candidate contribution.** The value of pooling evidence across a small audit can be measured separately from the value of voting on the next case. A judge chosen using all 25 labels exceeds even a shared hindsight rule restricted to the current minority's audit counts and size on both fixed archives. The difference reverses when the mapping sees seat ranks. Among votes that maximize pilot agreement, a three-way partition of the ties places a [lower bound on subsequent calls](judge-ties/README.md#a-lower-bound-on-calls). The archive tests show when the usual baselines can mislead. They cannot establish that this decomposition is novel, that the pattern persists on fresh judges or that deployment would be safer.

## Which question is worth defending?

**When five judges disagree, should we use a small set of reliable labels to learn a vote or to select one judge?** Separate two possible uses of the team. Looking at how a member performed across other splits can improve a decision learned from the pilot. Paying several judges for each later case is a different commitment.

| Evidence | Strongest supported reading | What could overturn it |
| --- | --- | --- |
| [RewardBench 2](monotone/README.md) | Constraining the fitted vote helped relative to fitting exceptions independently. The advantage over a same-size scrambled class was 0.099 points. | An error in the paired design, or a straightforward competitor explaining the narrow structural gain. |
| [Stanford preferences](local-information/README.md) | A rank-neutral fit again exceeded the best common mapping of local audit counts and minority size on the fixed data. | The observed advantage already fails the stability test. Better prior information could change the decision. |
| [Member selection](local-information/figures/decisions.pdf) | With 25 labels, averaging over a fixed roster, the selected member was competitive on one archive and better on the other. It needs one judgment per new case. | A new population where combining votes improves an independently measured outcome enough to justify additional calls. |
| [Tie rule](judge-ties/figures/ties.pdf) | With the same pilot accuracy, the lowest estimated cost vote came within 0.01 points of selection on both archives at 1.48 and 1.45 calls. | Direct costs and independently verified benefits on a fresh population. Current ranges do not establish equivalence. |
| [Counterexamples](local-information/bound.md) | Exceeding the specified hindsight ceiling is neither sufficient nor necessary for beating single selection. | A mistake in the logic or exhaustive enumeration. Empirical proxy labels cannot validate the noiseless model assumptions. |

The original [Qwen training comparison](comparison/results.md) remains complete with a zero primary approval effect at every seed. The [calibration study](calibration/results.md) covered 240,000 Qwen judgments on new controlled cases. It left the primary contrast unresolved and Gemma failed the eligibility screen. Independent [calibration review](reviews/calibration/README.md) found sensitivity to shrinkage and an unsuccessful gap control. Neither study tests the new vote question. Keep them separate from the judge comparisons, including when explaining why the direction changed.

## Progress against the reference standard

The [ApexLM report and host note](https://pretrainbench.org/papers/1123-192759-70e0/) distinguish internal measurements from the organizer's evaluation. One useful lesson is that a comparison can change when wall time replaces token count as the budget. Here the empirical ranking changes when a team spends its labels on selection and pays for every future judgment.

| Standard | Evidence today | Missing before submission |
| --- | --- | --- |
| Explicit hypotheses and falsification | [Pre-analysis records](monotone/plan.md), [prospective challenge](local-information/plan.md), paired intervals, negative findings and historical commit sequence | External critique, verified provenance and independent registration for any new confirmatory question |
| Controls and alternative explanations | Same-size scrambled rules, ridge, length, prior ranks, single selection, varying audit budgets, label direction checks and logical counterexamples | A defensible model of what side information a practitioner would have. The restricted oracle omits unlabeled frequencies and all per-member history |
| Reproduction | Source hashes, pilot isolation, [raw recount](local-information/provenance/summary.csv), CPU replays, [source-only package](reviews/selection/package.md), [offline explorer](monotone/figures/explorer.html) | Independent calculation on another machine and review of permissions for each component |
| Generalization and measurement | Multiple preference sources, overlapping rosters and sensitivity to resampled prompts and pilots | New judge developers, independently adjudicated outcomes, evaluation of label ambiguity and direct measurements of inference time and cost |
| Originality | [Closest work](literature.md#selecting-one-judge-or-learning-a-vote--26-december-2026-utc) already studies selection, vote-pattern fitting, correlated errors and query cost | Check the exact shared-information restriction and practical implication against prior theory and experiments. A finite inequality alone may be too narrow |

## Previous priority order

1. **Independent reproduction and challenge.** The [summary review](reviews/selection/README.md) and [second code path](../../scripts/check_judge_ties.py) are complete. A fresh external investigator could now check the result directly. Estimated machine cost from the [local verification](log.md#2026-12-26--natural-task-feasibility) is about three CPU minutes for the two-study package on the current Mac after caching, plus initial downloads. The extended package took about eight minutes including the tie reanalysis. Allow roughly 1–2 reviewer-hours to check the estimand, reproduce one contrast separately and identify a concrete objection. This is an estimate of reviewer effort. No GPU needed. A failure here takes priority over adding evidence.
2. **Choose the decision and label source before more inference.** An example is screening which of two answers correctly reports an externally checkable numerical comparison from a source table. Require independent units, a reference with verifiable provenance and a rule for invalid or tied answers. Use a fresh roster, record all available priors, lock one real deployment comparison and retain a random audit of agreements to check absolute error. This would address a different target from social preference. A small pilot should first establish eligibility, ambiguity, resource use and a plausible rate of disagreement. If the same data or models would be reused, describe the check as development.
3. **Only if the measurement is credible**, test whether the gain in verified decisions offsets incremental cost relative to selecting a member. Include a reliability-weighted vote and an explicit prior alongside majority and ridge in development. [Prior work](literature.md#selection-and-tie-costs) shows why the result may change when priors, label allocation and panel quality change. Varying the original training seeds, trying another public preference split or increasing the size of the judge models alone does not settle this question. A selection win or a well-powered null would change how to allocate review resources.

## What would a prospective comparison cost?

These are **planning examples, not a registered protocol or observations**. They concern one fixed roster and one realized pilot. For two frozen binary policies, an item on which they agree cannot change the accuracy difference. If they disagree, exactly one is correct under an unambiguous binary reference. Screen all cases and obtain blind adjudication of every disagreement. Absolute accuracy or safety requires separate labels on agreements too.

Let q be the fraction of future pairs on which the policies disagree in expectation. Let δ be their true difference in accuracy, expressed as a fraction. Among N independent cases the disagreement count M is binomial with probability q. Conditional on M, the number favoring the vote is binomial with probability (1 + δ/q)/2. The [calculator](../../scripts/review_resources.py) sums the conditional two-sided exact rejection probabilities over this distribution of M. It tests equality at 5% and finds the first multiple of 100 cases with at least 80% power. See the [conditional McNemar test](https://pmc.ncbi.nlm.nih.gov/articles/PMC3898531/) for background. Detecting a difference from zero is easier than establishing superiority by a prespecified minimum margin.

| Assumed disagreement | Assumed gap | Evaluation pairs | Expected labels on disagreements | 95th percentile of labels |
| ---: | ---: | ---: | ---: | ---: |
| 3% | 1 point | 2,500 | 75 | 89 |
| 6.53% | 1 point | 5,300 | 346 | 376 |
| 6.53% | 0.5 points | 20,900 | 1,365 | 1,424 |
| 10% | 1 point | 8,100 | 810 | 855 |
| 20% | 1 point | 15,900 | 3,180 | 3,263 |

[Eight scenarios and unrounded outputs](reviews/selection/resources.csv). The 6.53% input equals the [Stanford corrections plus harms](local-information/results/summary.csv). That was an average across audits and teams, so it may be far from a particular deployment's q. A small q makes a fixed δ easier to detect because successful changes must be more concentrated among disagreements.

- **Human work.** Add 25 reference labels from pilot disagreements. At two independent two-minute ratings per item, the 6.53% examples require about 25 or 93 person-hours before arbitration, invalid examples, training, agreement checks or source curation. A verified programmatic reference could reduce this burden. It would need its own accuracy audit.
- **Inference.** Assuming 600 pilot pairs, all five judges screened on pilot and evaluation, and two candidate scores totaling 2,048 processed tokens per judge and pair, these examples cost 29,500 or 107,500 pair judgments. At an illustrative sustained 1,500–10,000 tokens/s they take about 1.7–11.2 or 6.1–40.8 device-hours. These are scenarios, not measured speeds or quotes. They omit model loading and retries. Benchmark the chosen models and record per-model rates before a rental decision.
- **Scope.** Pilot uncertainty, correlated cases, unresolvable labels, replication across judge rosters, comparison across multiple learning strategies and a claim of noninferiority each need a different design. The power calculation covers none of those. No new spending has been initiated.

### Planning for an informative negative result

A separate [one-sided planning calculation](reviews/selection/margins.md) asks what it would take to rule out a panel benefit of a given size if the two fixed policies were equally accurate. With the same 6.53% illustrative disagreement, 80% power and a conservative 5% error bound, excluding a benefit of at least 1 pp takes 5,700 pairs and about 372 disagreement labels. For 0.5 pp the corresponding figures are 20,300 and 1,325. These are illustrative future margins. They were never applied to the archive studies. A defensible margin depends on the consequences of errors and actual cost per pair. Measure the quality and expense of verifying a decision before committing to model inference.

To regenerate the original resource table from the repository root, pass a new path to `uv run --locked python scripts/review_resources.py PATH.csv`. The [tests](../../tests/test_judge_review.py) check conditional tails against integer binomial coefficients and enumerate all outcomes of seven independent cases.
