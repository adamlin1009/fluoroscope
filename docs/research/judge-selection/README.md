# What do extra judges buy after a good audit?

**Outcome · 26 December 2026 UTC.** The [external evaluation](../judgefolio/README.md) completed the plan below. The vote beat matched selection by 0.728 pp and lost to hindsight by 0.994 pp at 100 labels. The [continuation test](../judgefolio/results/screen.json) failed. [Close the protocol](../judgefolio/assessment.md). The original direction decision follows.

**Direction decision · 26 December 2026 UTC.** Concentrate on judge selection. Give the question at most two days of feasibility work before committing a month. The public benchmark is a way to decide whether the next study is worth doing. No new inference, rental or release is needed to make this decision.

> **After auditing a team of AI judges, can a vote correct mistakes that even the best fixed member would make on future cases?**

If yes, extra calls can buy information for oversight. If a panel only beats the member we happened to pick from a small audit, better selection might achieve the same result for one call. That distinction matters for safety evaluation, where a misleading win over a weak baseline can lead to misplaced confidence.

[Independent review and disagreement](review.md) · [Evidence from saved refits](evidence.md) · [JudgeFolio inventory](source.md) · [Closest work](../literature.md#what-would-a-new-judge-selection-study-add)

## Why this question

Our cheap voting rule essentially tied single selection on two preference archives at 25 labels. It still used 45–48% more calls. A different rule, ridge voting, gained roughly 0.6 points **relative to selection** on each archive when the audit grew from 25 to 100. Its *absolute lead* at 100 was only 0.21 and 0.60 points. These are [exploratory results](evidence.md), with overlapping judges. We have no basis yet for recommending more calls or attributing the result to shared errors.

![Exploratory relationship between pilot budget and the value of a regularized vote.](budgets.png)

## One comparison worth making

For a given task and evaluation split, let **V** be the agreement of a vote fitted on pilot data, **S** the agreement of a member selected without evaluation answers and **H** the greatest agreement achieved by any single member on those exact evaluation cases. Use the same scoring and denominators for all three.

**V − S = (V − H) + (H − S).**

The second term is the price of missing the best fixed member on this finite set. For any distribution over fixed members, expected accuracy is a weighted average of member accuracies, hence at most H. If V beats H, better fixed-member selection alone cannot explain the whole advantage. A comparison against H favors the individual by letting it see answers after the fact. **A loss cannot show that selecting the winner in advance was feasible.** The bound excludes case-specific routing, recalibration of a member's output and external tools. This identity is an accounting check. Its algebra is not a novelty claim.

## Proposed two-day limit

This is a research decision, not a completed study or a public preregistration. The [12 eligible tasks](inventory.csv) have not been scored here.

1. **Prove feasibility without test outcomes.** Rehearse on released training sources with entire sources held out. Check split integrity, missing votes, reference semantics, sensitivity to large clusters and the effect of choosing the maximum of 30 noisy estimates. Build one public-data adaptation of [JudgeFolio](https://arxiv.org/abs/2612.10937) using the available training references, the published source exclusions, constants and global fallback when family history is absent. The authors’ full prior needs unavailable references. Record the exact configuration and verify the arithmetic separately. Stop if the comparison cannot be implemented or interpreted.
2. **Specify one external check before any test outcomes.** Use all 30 judges, one fixed 100-label audit per split, the authors’ entropy ordering and cluster splits. Give the practical single the same history-adjusted skill estimates used by the panel. Compute H separately within each task and split, then average differences over splits and give each source the same weight. Count a missing single as an error and an empty panel as an error. Split tied labels evenly. Report whether the advantage survives removing missing-vote rows. Include the pilot screen, labeled cases and later attempted judgments separately. Calls cannot establish financial savings.
3. **Decide once.** The proposed primary contrast is V − H in percentage points of agreement. Require more than **one additional correct decision per 100** on average and a positive lower 2.5th percentile under paired whole-cluster resampling. Preserve a cluster's identity across all splits, recompute the hindsight winner in each resample and show the individual source effects. Treat the range as sensitivity for these data. If one source removal reverses the sign or invalid responses alone explain the win, decline to expand. The one-point threshold is an investigator-facing research screen, not a universal cost threshold. Missing this bar closes the proposal without proving equivalence. Do not tune the budget, roster, task subset or rule after seeing the result.

**If it passes**, the next month has one purpose. Test the same decision on real safety evaluations with named, independently developed models, adjudicated harmful and benign examples, and actual cost measurements. Report missed harms at matched false-alarm rates. The [anonymous archive](source.md) alone cannot establish that result. **Otherwise**, report the boundary on these data and end this line.

**Work set aside.** No WikiQA reranking, additional position or arithmetic tests, new synthetic tasks, adapter runs or general ensemble search. The [completed original comparison](../comparison/results.md) remains closed to reuse. No final paper during this phase.
