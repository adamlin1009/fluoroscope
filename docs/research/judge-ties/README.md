# How much does a tie cost?

**Exploratory reanalysis · 26 December 2026 UTC.** With 25 labels, about three quarters of the pilots had several equally accurate voting rules. Choosing the one with the lowest estimated cost improved reference agreement over the original tie rule and saved calls on both archives. It still needed **45–48% more judgments** than selecting a single member, with no clear advantage in agreement. A single member chosen using the *whole* audit also beat a powerful but information-limited competitor.

[Explore all 24 settings offline](figures/index.html) · [Question and predictions](plan.md) · [Independent review](../reviews/selection/README.md) · [Earlier results](../audits.md#what-25-labels-bought) · [Verification](#reproduce)

![Relative to the selected member, changing the tie rule moves both agreement estimates towards zero and reduces average calls.](figures/ties.png)

[Vector figure](figures/ties.pdf) · [Point estimates](results/summary.csv) · [RewardBench 2 refits](sensitivity/rb2/joint.csv) · [Stanford refits](sensitivity/shp/joint.csv)

## Why ties matter

Five judges screen every pilot pair. An audit labels 25 of the pairs where the judges disagree, sampled without replacement. For a new pair, a rule has to choose one of the two answers. The 81 candidate rules include majority, following any one judge and all other [monotone votes with answer symmetry and unanimity](../monotone/README.md#each-of-these-rules-is-a-positive-weighted-vote). Each rule can be implemented by a weighted vote. Membership of the winning minority, such as judges 2 and 5, can determine whether the rule overrides majority.

**Selection** uses the labeled pilot disagreements to pick one judge with the most correct answers. The three fits below all maximize pilot agreement on the same 81 rules. Only the tie decision changes.

1. **Fewest exceptions** is the original fit. It favors the fewest minority patterns that can overrule the majority. Following one member accepts five such patterns. Any genuine panel accepts at most four. Whenever a single and a panel tie, this fit chooses a panel.
2. **One judge if tied** picks the best single when it can match the best panel. Otherwise it applies the original fit.
3. **Lowest estimated cost** takes a tied maximizer needing the fewest judgments on the unlabeled pilot distribution, then breaks remaining ties as in the original. An [exact query tree](../monotone/cost-plan.md) can stop early only when every completion gives the same answer.

Further ties use prior order on RewardBench 2 and uniform averaging on Stanford. The cheapest decision uses unlabeled ballot frequencies beyond the audited disagreements. That side information is available from the screen and unused by ordinary selection. This comparison cannot isolate the effect of price alone. The ballots are the same for every method. This is a comparison of simulated equally priced judgments. Screening costs 2,940 pair judgments on RewardBench 2 and 2,925 on Stanford per team before any new cases. A call on a new pair can itself require two scalar scores. We measured neither latency nor monetary cost.

## Where the difference comes from

All differences are in percentage points of agreement with recorded references. Brackets give the central 95% of paired refits. They assess sensitivity to sampling both pools. They do not cover variation across new model developers, and none of the exploratory comparisons has a multiplicity adjustment.

| At 25 labels | RewardBench 2 | Stanford Human Preferences |
| --- | ---: | ---: |
| Lowest cost minus original | +0.329 [+0.114, +0.528] | +0.601 [+0.276, +0.914] |
| Change from accepting a tied single | +0.219 [+0.052, +0.384] | +0.390 [+0.124, +0.645] |
| Further change from choosing among panels | +0.110 [+0.051, +0.169] | +0.212 [+0.124, +0.305] |
| Lowest cost minus selection | +0.006 [−0.188, +0.229] | −0.009 [−0.208, +0.194] |
| Lowest cost minus majority | +2.267 [+1.524, +2.770] | +3.143 [+2.272, +4.011] |
| Lowest cost minus ridge | +0.402 [+0.235, +0.717] | −0.016 [−0.474, +0.507] |
| Change in calls from original to lowest cost | −0.636 [−0.717, −0.574] | −0.714 [−0.790, −0.651] |

The second and third rows add to the first before rounding. They split the difference by whether a single can attain the best pilot score. One component changes **which kind** of rule wins. The other changes **which panel** wins even when no member could tie. The uncertainty ranges need not add. The small gaps against selection do not establish equivalence.

| Best on the pilot | RB2 share | RB2 original gap | Stanford share | Stanford original gap |
| --- | ---: | ---: | ---: | ---: |
| Only single judges | 20.80% | 0.000 | 19.94% | 0.000 |
| Both a single and a panel | 38.06% | −0.219 | 42.07% | −0.390 |
| Only panels | 41.14% | −0.104 | 37.99% | −0.221 |

[Breakdown](results/breakdown.csv). Each gap is a contribution to the **overall** original-minus-selection difference. It already includes the group's share of all draws. The first two groups contribute exactly zero for the cheapest vote. The last group alone gives its residual difference from selection. Ties among any rules occurred on 75.33% and 75.30% of draws. The narrower second row requires that both kinds of rules tie. Replacing one panel with another can therefore still matter in the third row.

## A lower bound on calls

Consider a rule fixed after one pilot draw. If one answer from one judge could certify the outcome on any case, unanimity forces the outcome to match that answer. Answer symmetry then forces the opposite outcome whenever that judge gives the opposite answer. The rule would follow that member everywhere. Every genuine panel therefore needs at least two answers **on every case** under exact evaluation. All rules need at least one.

Write *p* for the fraction of pilot draws on which a panel strictly outperforms every single. **Every procedure choosing a pilot maximizer has mean cost at least 1 + p** over those draws. This bound permits randomized choices among maximizers. It holds for any future ballots under the requirement to be correct on all possible completions. The observed *p* depends on the specific pilots and draws.

At 25 labels the [bounds](bounds/constraints.csv) are 1.411 and 1.380 calls. The cheapest fits used 1.481 and 1.452, only 0.069 and 0.072 above these lower bounds before rounding. This does not prove that the bound is attainable or the tested procedure is cost optimal on new cases. To escape this constraint one could give up exact pilot maximization, use a different class of rules or tolerate approximate evaluation.

## What more labels changed

![Differences against selection and mean judgments at four budgets. With all labels, the two archives give different signs versus selection.](figures/budgets.png)

[Vector figure](figures/budgets.pdf) · [All budgets](results/summary.csv) · [Best and worst fixed votes per audit](bounds/constraints.csv)

| Budget | RB2 vs selection | Stanford vs selection | RB2 vs ridge | Stanford vs ridge |
| --- | ---: | ---: | ---: | ---: |
| 25 | +0.006 | −0.009 | +0.402 | −0.016 |
| 50 | +0.058 | −0.089 | +0.045 | −0.447 |
| 100 | +0.156 | −0.144 | −0.054 | −0.749 |
| All | +0.328 | −0.080 | +0.032 | −0.977 |

Each row compares the lowest estimated cost maximizer to fits with the same labels. “All” averages 341.4 labels on RewardBench 2 and 448.1 on Stanford. With all labels, the gap versus selection has ranges [−0.015, +0.513] and [−0.834, +0.465]. Relative to 25 labels the paired changes in this gap are +0.322 [−0.018, +0.493] and −0.071 [−0.836, +0.416]. The predicted common gain from increasing the pilot did not appear. The Stanford gap versus ridge with all labels was −0.977 [−1.597, −0.238]. Ridge is an agreement comparator only.

The green upper curve lets someone see every evaluation reference and choose **one fixed rule per team and draw** among those maximizing pilot agreement. It bounds the mean agreement of any tie decision on these draws. It does not permit switching rules for different evaluation pairs. On Stanford with all pilot disagreements, even this hindsight choice is just 0.0017 points ahead of selection. Recomputed across both pools its range is [−0.792, +0.520]. This strikingly small fixed-data difference has no claim to precision on other data.

## Did panels win among similarly skilled judges?

The [planned cutoff](plan.md#does-the-strength-of-the-judges-matter) requires the best and worst judges to be within 10 percentage points of each other on estimated whole-pilot agreement. With *b* sampled disagreements and *K* disagreements among *N* pilot cases, take the range of the five correct counts, divide by *b* and multiply by *K/N*. The judges have identical accuracy on the unanimous cases. This uses the same noisy labels as selection. The comparison is conditional on the **draw** as well as the team.

| At 25 labels | RewardBench 2 | Stanford |
| --- | ---: | ---: |
| Closely matched share | 2.479% | 0.302% |
| Teams contributing at least one draw | 221 of 462 | 35 of 89 |
| Effective count from concentration of weights | 62.5 | 8.9 |
| Lowest cost minus selection, close | +0.106 [−0.404, +0.751] | +0.397 [−1.115, +1.798] |
| Lowest cost minus selection, wider spread | +0.003 | −0.010 |
| Lowest cost minus majority, close | −0.287 | −0.762 |
| Lowest cost minus ridge, close | +0.202 | +0.892 |

The close-team point estimates are more favorable against selection, as predicted. The proposed decision rule fails. On both sources the gap against selection crosses zero under resampling and reverses for at least one [namespace omission](results/leave_out.csv). On Stanford the Ray2333 omission leaves no closely matched draws and other omissions can leave only one contributing team. A namespace denotes the model repository owner. Neither namespaces nor overlapping teams are independent replicates.

**Separate labels for the grouping.** With the 25 sampled positions removed, the unused disagreements alone put 0.672% of RewardBench 2 draws in the close group. Fourteen teams contributed, with effective count 4.1. Lowest cost beat selection by 0.880 points and lost to majority by 0.074. No Stanford draw qualified. Only 5 of 500 joint replicates had any such Stanford draws, and zero had any close teams with the full pilot. No stable comparison is available there. Leave the cutoff unchanged. This diagnostic requires labels unavailable to a 25-label procedure.

## Information in the pilot and the cost of using it

![The selected judge beats the local counts and size ceiling on both archives. Adding seat ranks to the ceiling reverses the sign.](figures/evidence.png)

[Vector figure](figures/evidence.pdf) · [Fixed limits](results/limits.csv) · [Derivation](../local-information/bound.md)

The local mapping sees how often the current dissenting set occurred in the 25 labels, how often it won, and its size. It uses the same mapping across teams and dissenters. Give it the best possible decision for each observable state **with hindsight**, averaging over all possible audits. Pool the probability-weighted gains across teams and patterns that look identical before choosing a decision. A judge selected once using all 25 labels can use evidence from other patterns, then decide each new pair alone.

| Selected member minus hindsight ceiling | RewardBench 2 | Stanford |
| --- | ---: | ---: |
| Local counts and minority size | +0.807 [+0.324, +1.221] | +0.960 [+0.299, +1.385] |
| Local counts and the ranks of the minority members | −0.703 [−1.230, −0.458] | −0.526 [−1.345, −0.044] |

The first row also follows by subtracting two previously known gaps. It is exploratory. The 99% bounds on simulation error of member selection alone are ±0.038 and ±0.057 pp on the fixed data. Brackets in the table address the broader refit sensitivity. Historical seat order can break residual ties on RewardBench 2. The Stanford single averages tied judges uniformly. An oracle with access to ranks can use a richer mapping and can fit noise. The reversal establishes a limit on the information claim. It does not show that a rank-aware mapping trained without hindsight would win.

The original vote's prospective [Stanford stability criterion](../local-information/README.md#finite-limit-and-sensitivity) still failed. Single selection doing better here reinforces the distinction between using information across the audit and needing multiple judges on a *new* case. The two archives have overlapping rosters and different reference signals. Their results concern agreement with benchmark choices and a proxy based on Reddit scores. They do not establish truth, model reasoning or safer deployment.

## Reproduce

Run in the synced Python 3.12 environment. The first command reconstructs all decisions from isolated pilot files, then scores, verifies and resamples. The second only renders from saved tables. Both commands also build an [offline viewer](figures/index.html) of the eight archive and budget settings and three tie policies. Save the HTML and open it locally. It embeds only the aggregate results. Add `--compare-pixels` on a matching graphics stack to compare the PNG pixels and viewer bytes. The optional `python scripts/check_tie_viewer.py` browser check needs Playwright and Chromium.

```bash
UV_OFFLINE=1 bash scripts/replay_judge_ties.sh
UV_OFFLINE=1 bash scripts/replay_judge_ties.sh --plots-only
uv run --locked pytest -q tests/test_judge_ties.py tests/test_judge_tie_records.py
```

- [Plan](plan.md) at `283611a`, [source commitments](decisions/sources.csv) and [team decisions](decisions/policies.csv) at `a945fca` before scoring, [run record](../log.md#2026-12-26--natural-task-feasibility). These are local records, after prior analyses of the same two data sources. No public preregistration. The original studies and the separate model-training endpoint remain unchanged.
- [Fitting](../../../scripts/judge_ties.py) recovers the original 25-label positions. Each `audit_ids_sha256` refers to this common prefix. Larger finite budgets use longer prefixes of the same permutations. Full pilots use all disagreements. The decision commitments cover all optimal sets and final choices. [Evaluation](../../../scripts/tie_evaluate.py) checks previous estimates and the [second implementation](../../../scripts/check_judge_ties.py) checks all 3,350,528 primary draws with whole ballots and an independent tree recursion. The second code path was written by the same AI investigator.
- [Per-team sums](results/team_sums.csv) are expectations over draws multiplied by the group indicator, including zero contributions. Sum across teams and divide by total mass to recover group means. The effective count is squared total mass divided by the sum of squared team masses. Interpret it as concentration only. Empty output cells have no support.
- [Joint refits](../../../scripts/tie_joint.py) use seeds 97801 and 97802. Keep all evaluations for a resampled group together across all methods and teams. Sample pilot positions with replacement and treat repeated positions as copies. Draw 32 and 128 audit subsets per team per replicate at 25 labels, respectively. Use all eligible disagreements for the larger endpoint. Minimum frame sizes were 101 and 260. [RewardBench 2 draws](sensitivity/rb2/draws.csv) · [Stanford draws](sensitivity/shp/draws.csv). The resampling streams differ from the earlier studies. Conditional comparisons can change group composition at different budgets.
- [Arithmetic of the bounds](../../../scripts/tie_bounds.py) · [Figures](../../../scripts/plot_judge_ties.py) · [Source-only review](../reviews/selection/README.md#separate-source-only-reproduction) · [Related work](../literature.md#selection-and-tie-costs) · [Source terms](../audits.md#sources-and-terms).

**Decision.** Conclude this archive check. Changing the tie rule explains much of the original deficit. Neither larger pilot budgets nor a close-team restriction supplied the prespecified reason to launch another panel comparison. Independent reproduction and a credible, externally verified decision task are higher priorities than further tuning on these archives.
