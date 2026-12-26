# Which disagreements deserve an exception?

**Five judges · RewardBench 2 · 26 December 2026 UTC.** We asked how to spend 25 reference labels on a fixed team of judges. Fitting their votes together under a monotonicity constraint gained **0.766 percentage points** over learning a separate exception for every minority. Selecting one member using the same labels was competitive and costs one vote per new pair. We would keep that simple comparison in any deployment test.

[Decision protocol](plan.md) · [Results](results) · [Offline vote explorer](figures/explorer.html) · [Reproduce](../audits.md) · [Three-judge precursor](../dissent/README.md)

**Subsequent check.** On [Stanford preferences](../local-information/README.md), the same finite comparison held after removing the prior ordering from the fitted vote. Its stability criterion failed. [The five-vote structure](../local-information/bound.md) also explains why accepting an unseen or tied minority in this fit means one member controls the whole decision.

## The decision in one example

Judges 1 and 2 pick A. Judges 3, 4 and 5 pick B. The rule must decide whether this particular pair of dissenters should beat the majority. If 1 and 2 are enough to make A win, switching judge 3 to A should keep A ahead. A rule that would now follow the remaining pair 4 and 5 violates **monotonicity**. No extra support for an answer should turn its victory into a defeat.

We required a unanimous verdict to stand and the names A and B to be interchangeable. Voter identities still matter. There are five possible lone dissenters and ten dissenting pairs. An unrestricted rule can make each of those 15 yes/no choices independently, giving 32,768 possible rules. Monotonicity leaves just 81.

- A winning singleton implies that judge always decides. There are five such rules.
- Otherwise the winning pairs must form a collection in which every two pairs share a member. Disjoint winning pairs give the violation above. Conversely, if a winning answer gains a vote and still has a minority voting against it, that new minority cannot contain an accepted pair disjoint from the original winning coalition. A coalition of three or more winning already cannot lose by gaining a vote, since singletons never win. The empty collection gives ordinary majority.
- We [enumerated the rules](../../../scripts/mono_rules.py) and [independently checked every one](../../../tests/test_monotone.py) on the five-vote cube.

Open [the local explorer](figures/explorer.html) in a browser to change votes, inspect the 15 possible patterns and try the first 12 pilot samples for each team. The example votes are hypothetical. Its agreement and cost table uses all 4,096 actual resamples for that team.

### Each of these rules is a positive weighted vote

This is the five-player case of a known result on constant-sum voting games, described by [Gvozdeva and Slinko](https://arxiv.org/pdf/0912.5364#page=4). Here is a direct construction. Give the winner to the side whose weights add up to more than half the total.

| Accepted minorities | One set of weights |
| --- | --- |
| None | Each judge has weight 1. |
| A winning singleton | That judge has weight 5, the others 1 each. |
| All accepted pairs share one judge, with k such pairs | Give the common judge 2k + 1, its k partners 3 each and the remaining judges 1 each. |
| The three pairs on a triangle | Give its three judges 3 each and the other two 1 each. |

Those are all possibilities. If two accepted pairs share judge i and a third pair omits i, it must join their two other members. A fourth distinct pair cannot meet all three sides of this triangle. In the shared-judge case the total is 4k + 5. A pair of the common judge and a partner reaches 2k + 4. The common judge and any nonpartner reach 2k + 2. Without the common judge the best possible pair has weight at most 4 when k = 1 and at most 6 when k ≥ 2. This proves that exactly the intended pairs win. All totals are odd. Conversely a positive weighted vote without ties satisfies all three requirements. [Exhaustive checks](../../../tests/test_monotone.py) compare all 81 representations against all 32 inputs.

This means that the main procedure is exact empirical accuracy maximization over the tie-free positive weighted votes on five seats. The ridge baseline minimizes a different loss, allows negative coefficients and has its own rules for ties and unanimity. The displayed integers are one representation of each decision function. They do not identify how reliable an individual judge is.

## Planned comparison

![The monotone rule outperforms unrestricted learning and matched-size scrambled rules. It does not improve on selecting a single judge.](figures/comparison.png)

[Vector figure](figures/comparison.pdf) · [Binary scores](results/summary.csv) · [Paired intervals](results/intervals.csv) · [Best of four](tournament/summary.csv) · [Four-way intervals](tournament/intervals.csv)

The [public data](https://arxiv.org/abs/2506.01937) contain a preferred answer and three rivals per standard item. A pilot prompt contributes one preferred-versus-rival pair chosen by a fixed hash. For each team, sample 25 distinct disagreements uniformly from the pilot and maximize agreement on them. All procedures see the same 25 labels. They get no evaluation references. The primary outcome is agreement on the preferred answer versus each rival, averaged over the three rivals and then over prompt rows and teams. The original four-way choice is secondary. Use one learned rule across all six matchups and choose the answer with the most wins, splitting credit among tied leaders.

| Alternative | Binary agreement | Monotone minus alternative, pp [95% interval] | Four-way agreement | Difference, pp [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| **Monotone fit** | **87.742%** | — | **77.853%** | — |
| Unrestricted fit, primary | 86.977% | +0.766 [+0.686, +0.844] | 76.452% | +1.402 [+1.264, +1.545] |
| Scrambled class of 81 | 87.643% | +0.099 [+0.084, +0.114] | 77.675% | +0.179 [+0.151, +0.206] |
| Pick one judge | 88.066% | −0.323 [−0.641, −0.020] | 78.162% | −0.309 [−0.827, +0.200] |
| Pick one judge or majority | 87.883% | −0.141 [−0.344, +0.052] | 77.946% | −0.092 [−0.424, +0.235] |
| Ridge vote | 87.669% | +0.073 [−0.202, +0.354] | 77.498% | +0.356 [−0.078, +0.792] |
| Ordinary majority | 85.804% | +1.938 [+1.593, +2.294] | 74.821% | +3.032 [+2.502, +3.571] |
| Prior top judge | 86.925% | +0.818 [+0.295, +1.333] | 75.857% | +1.996 [+1.124, +2.876] |
| Mean standardized score | 85.994% | +1.748 [+1.321, +2.163] | 74.211% | +3.642 [+2.832, +4.464] |
| Random member | 77.719% | +10.023 [+9.495, +10.549] | 63.278% | +14.575 [+13.797, +15.341] |

**Two predictions held.** The monotone fit beat unrestricted fitting. It also beat an equal-sized class built by [permuting the ten pair identities](decisions/scrambles.csv) while retaining the single-member rules and the distribution of exception counts. The second advantage is about a tenth of a point. The scramble changes which favorable judgments can be combined. It may change correlations with strong members. It cannot isolate a unique causal mechanism. An [exploratory check](cost/intervals.csv) forcing the scrambled fit to select the same number of exceptions left a +0.065 [+0.057, +0.073] pp gap.

**The practical criterion failed.** The [plan](plan.md) required a win against every specified practical competitor. The monotone fit did worse than selecting one judge under the primary resampling design. In [500 refits varying pilot and evaluation groups together](sensitivity/joint.csv), the range for that contrast crossed zero [−0.780, +0.061]. The corresponding ranges stayed positive against unrestricted [+0.581, +1.009] and scrambled [+0.054, +0.145] fits. There is no robust basis to recommend paying for the panel over a pilot-selected judge. Superiority of the single judge also remains uncertain when both inputs vary.

### How much does the comparison depend on the inputs?

- All 462 [team estimates](results/teams.csv) favored the monotone over unrestricted fit, ranging from +0.023 to +2.341 pp. Only 178 favored it over selecting one judge. These teams share prompts and judges. The counts are descriptive and have no interpretation as independent replications.
- The primary contrast stayed positive [in each category, leaving out each category and omitting each judge](results/sensitivity.csv). It was +0.762 pp after removing the 129 evaluation rows with any tied scalar scores. There were 144 individual tied ballots.
- On [300 Safety prompts](tournament/summary.csv), best-of-four agreement reached 90.15% for the monotone fit, 84.83% for majority, 92.27% for selecting one and 92.32% for the prior top member. These are descriptive subsets of a reference-agreement task. They cannot establish safety in use.
- [At 10 labels](results/summary.csv), the monotone fit scored 86.82% and single selection 87.28%. At 100, ridge voting led on this archive with 88.88% vs 88.75% and 88.67% respectively. Fitting on every pilot disagreement (341 on average) gave 89.14% for the monotone fit and 88.88% for unrestricted. The [hindsight ceilings](results/ceilings.csv) are 89.33% and 89.46%. This measurement on fixed prompts does not justify choosing new budgets after the fact.

## What did the constrained fit give up?

**Exploratory, after seeing the primary result.** [Support plan](support-plan.md) · [Decomposition](support/changes.csv) · [Sensitivity](support/intervals.csv)

Only a minority pattern's own pilot wins and losses determine the unrestricted choice. Contradicting a strict winner costs training accuracy. Completing a missing or tied pattern costs nothing. We constructed the most direct control by keeping every strict local winner and using the monotone decision on every unresolved pattern. That control remains an empirical accuracy maximizer.

| Change to the fitted rule | Gain in evaluation agreement |
| --- | ---: |
| Complete unseen and tied patterns as in the monotone fit | +0.191 [+0.149, +0.235] pp |
| Also reject the strict winners that conflict with the monotone fit | +0.575 [+0.488, +0.658] pp |
| Total change | +0.766 [+0.686, +0.844] pp |

The second step sacrificed **0.752 correct pilot decisions per 25 labels** on average. The largest gain, +0.512 points, came from rejecting some one-vote wins by the minority. [Rejecting all such wins](support/scores.csv) lost 0.233 points relative to unrestricted. Among [one-vote wins](limits/one_vote.csv) the fitted rule kept, the minority agreed with the evaluation reference on 64.98% of corresponding decisions. Among those rejected, it agreed on 32.62%. These are different sets of decisions. Neither comparison assigns a causal effect to overruling a vote.

The result is sensitive in magnitude to tie priorities. Putting identical odds on each minority exception and averaging pilot accuracy maximizers within each class gave +0.698 points in the limit favoring the fewest exceptions, +1.225 points at odds 1 to 4, and +2.050 points at equal odds. The [sparsest uniform tie variant](support/scores.csv) reaches 87.675% and treats permutations of the five judges identically. The main fit instead breaks remaining ties by the lowest mask integer using seat order.

## Could some better local threshold do as well?

![For a single favorable label, accepted patterns repeat more often than rejected ones. In hindsight, even an optimized local rule using vote counts and dissent size falls short. Ranks raise this ceiling.](figures/information.png)

[Vector figure](figures/information.pdf) · [Bound and derivation](limits-plan.md) · [Ceilings](limits/limits.csv) · [Local contributions](limits/weights.csv)

Consider any shared rule that sees only the number of labels for this minority pattern, how many the minority won and whether one or two voters dissented. Allow even a different arbitrary action for **every** such combination. Give it evaluation answers to choose the best mapping. The optimum still reaches only **87.259%** on these teams and data, 0.483 points below the learned monotone vote. That upper bound also covers randomized policies because the expected gain in each cell is linear in the probability of following the minority. We calculate the weight of every possible cell using the exact sampling law, including cells absent in the simulations.

This bound is about the available information. A single shared policy using only those features cannot recover the measured performance here. There are several ways to add information. The monotone learner uses decisions on other patterns. Giving a local rule the identities of the dissenting judges raises its hindsight ceiling to 88.586%. Knowing their seats in the team's historical ranking instead gives 88.769%. Whether an attainable historical prior can match the constrained fit remains open. Team-specific rules, other unlabeled frequencies and additional evidence fall outside the counts-only bound.

The ±0.0383 pp conservative 99% bound on simulation error for the original monotone estimate assumes independent pseudorandom samples across teams and draws. It uses Hoeffding's inequality with the within-team ranges over the 81 rules. It concerns computation for the fixed archive. It cannot bound the error in a new corpus.

## Do we need to query all five?

![Exact stopping needs 2.12 judges on average and 1.48 when cost breaks pilot ties. Restricting the roster can reverse the comparison to one judge.](figures/cost.png)

[Vector figure](figures/cost.pdf) · [Exploratory plan](cost-plan.md) · [Calls](cost/summary.csv) · [Roster sensitivity](cost/roster.csv) · [Contrasts](cost/intervals.csv)

The pilot screens 588 pairs with all five judges, or **2,940 pair judgments** per team. A label then resolves all judges on one disagreement. For later pairs, ask for votes in sequence and stop once every completion yields the same verdict. A [dynamic program](../../../scripts/mono_query.py) chooses the order using unlabeled pilot ballots. It minimizes expected calls on that distribution, includes both answer orders, and checks all 32 complete ballots for every rule. One pair judgment may involve two scores. Larger models can cost much more than smaller ones. This count does not measure dollars, time or the cost of best-of-four scoring.

- **Original rule.** A learned tree averaged 2.117 votes per new pair against 2.120 with an optimized fixed order and 2.391 using prior rank order. Adapting the order saved little beyond the best fixed sequence, and increased use for 13 of the 462 teams.
- **Cheaper tie resolution.** In 75.33% of fits several monotone rules maximized pilot agreement. Choosing the cheapest such rule on the pilot changed 72.96% of choices and reduced subsequent calls to 1.481. Agreement rose by 0.329 [+0.152, +0.513] pp over the original fit. Compared with picking one judge, it took 0.481 extra calls for a +0.006 [−0.137, +0.142] pp difference. This is a post-result comparison.
- **Strong roster.** For the single team containing the top five judges by earlier rank, the original fit scored 90.34% and selection 89.39%. Ordinary majority scored 90.08%. One team cannot stand in for all strong teams.

## Provenance and interpretation

The [source manifest](sources.csv) pins 19 inputs from AllenAI. Of 1,865 reference rows we [excluded](votes/filters.csv) 102 with another task format, seven with prior prompt overlap and four with invalid or repeated responses. The [initial import](initial-import/roster.csv) failed because of repeated source keys. The [revision](votes/roster.csv) skips all ten ambiguous and ten absent keys in every judge file. One previously ranked classifier per namespace remained, for 11 judges. We retained one pilot row per source group, giving [588 pilot groups, 1,143 evaluation rows and 1,142 evaluation groups](votes/coverage.csv). A deterministic digest resolves scalar ties independently of reference direction.

The plan (`3425f1e`) preceded the included scores. The [committed masks](decisions/masks.csv) identify decisions fitted in a pilot-only directory (`24f2e15`) before [evaluation](results/cases.csv) (`38516ef`). For each team the 4,096 samples approximate its expected performance over possible audits. The [simulation check](results/crosscheck.csv) differs from the exact unrestricted mean by −0.00027 pp. The primary 95% intervals use 4,000 paired evaluation prompt resamples with the roster and pilot fixed. Secondary intervals are descriptive. [Direct recounting](provenance/direct.csv) from raw scores matched both main outcomes for each row and each team within rounding.

Reference labels were already public. We cannot exclude model-developer exposure. The transformed binary endpoint and equal-share best-of-four metric differ from leaderboard scoring. This was AI-assisted research with access separated in code, no external registration and no independent verification of labels. [Full record](../log.md#2026-12-26--natural-task-feasibility) · [Sources and terms](../audits.md#sources-and-terms)
