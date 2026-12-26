# Can the same 25 labels teach us when to trust a minority?

**Stanford Human Preferences · 26 December 2026 UTC.** On a new set of posts, a weighted vote beat even the best retrospective rule that used only vote counts for the current set of dissenters and their number. The margin was small and sensitive to the data and judge pool. **Selecting one judge with the same 25 labels beat the vote by 0.610 percentage points and required fewer judgments.**

[Plan](plan.md) · [Paired results](results/comparisons.csv) · [Joint sensitivity](sensitivity/joint.csv) · [Direct recount](provenance/summary.csv) · [Earlier five-judge study](../monotone/README.md) · [Replay](#reproduce)

![Point estimates and paired ranges on two studies. The vote beats majority and separate exceptions on both and trails single selection on both.](figures/decisions.png)

[Vector comparison](figures/decisions.pdf). The two studies differ in teams, labels, tie rules, and pilot procedures. They share some judges. No pooled estimate or claim of independent model-family replication.

## Three questions with different answers

1. **Can all 25 labels help a rule decide what to do with today's dissenters?** Yes, on this fixed archive. Suppose judges 1 and 2 oppose the other three. A local rule sees how many audited items had this very split, how often 1 and 2 won, and that there are two of them. It has no idea which judges they are or how those judges did in other splits. We let the rule designer see the evaluation results and pick the best common mapping from these three numbers to a verdict. Even this advantage fell short of a weighted vote fitted on all 25 labels without historical rankings.
2. **Is that advantage stable?** The planned test failed. Recomputing the best local rule on new samples of the same posts gave ranges crossing zero. Omitting one model namespace could also reverse the result.
3. **Should a team pay to combine votes?** This study gives no such reason. Picking one judge uses information from every split as well. The selected judge matched the reference more often and only takes one call. A learned panel has to earn its extra calls against that alternative.

[Two exact counterexamples](bound.md#a-balanced-example-with-all-81-possible-reference-rules) show why the first and third questions are logically separate. Under a reference that always follows one judge, a trained vote can beat the local ceiling. Under a reference that truly needs three, a trained vote can tie that ceiling yet beat every individual. These are mathematical examples created after the analysis. [Vary the number of labels](figures/examples.html) by downloading the offline illustration and opening it locally.

## What the labels mean

The [Stanford dataset](https://huggingface.co/datasets/stanfordnlp/SHP/blob/e94b5f32602712d78ed494fe79105b1959396686/README.md) uses the timing and scores of replies to Reddit posts to infer which reply readers favored. These preferences can reflect exposure, style or community norms. No adjudicator certified factual accuracy, harmlessness or which response should be deployed. All scores below measure agreement with this proxy.

The [AllenAI conversion](https://huggingface.co/datasets/allenai/preference-test-sets/blob/0d1fa41424b53512142c01579802f6a5143aebfb/build_dataset.ipynb) keeps pairs with a score ratio above 1.5 and a combined score above 10. Its seed-42 shuffle selects one pair per post. From [18,409 original pairs](provenance/original.csv) in 18 communities, 10,371 eligible pairs yielded 1,741 unique posts. We reconstructed all 1,741 in order and verified that the favored answer always arrived later and scored higher. One pilot post had two matching text pairs with the same preference. Replaying the shuffle resolved the source row.

- [Alignment](votes/roster.csv) succeeded for all 13 classifiers and all items. No normalized post exactly matched the earlier input files. This check cannot detect paraphrases or exposure in model training.
- [Pilot](votes/coverage.csv) and evaluation membership use a pre-existing hash of the post text. Four pilot posts with tied model scores were excluded, leaving 585. All 1,152 evaluation posts remain. Nine have a tie. We averaged over every independent fair tie resolution, using the same ballots for both sides of each comparison.
- All 89 teams of five with distinct model namespaces have equal weight. Each gets its own audit. They overlap heavily. Neither the teams nor the simulated audits count as independent research replications.
- A team's [25 reference labels](decisions/teams.csv) cover a simple random sample without replacement from its 297–511 pilot disagreements. Every fitted procedure sees the same sample or its exact distribution. The [weighted procedure](../../../scripts/info_fit.py) maximizes sample agreement over [all 81 tie-free positive weighted votes](../monotone/README.md#each-of-these-rules-is-a-positive-weighted-vote). Break ties by accepting the fewest minority patterns, then uniformly among tied functions. This treats seats symmetrically before seeing the labels. The five single-member decisions belong to this class.

## Finite limit and sensitivity

The [calculation](bound.md) gives every shared local mapping its best possible expected agreement, maximizing **after pooling** the signed changes at each information state. Evaluation labels enter only the hindsight ceilings. Weights for those ceilings are exact finite sampling probabilities. The fitted vote averaged **78.529%** over 16,384 sampled audits per team.

| Information available to the hindsight rule | [Best agreement](results/finite.csv) | Vote minus best, pp | [95% range varying both pools](sensitivity/joint.csv) |
| --- | ---: | ---: | ---: |
| Counts of labels and wins in this pattern | 77.986% | +0.543 | [−0.136, +0.820] |
| Counts and minority size, primary | 78.179% | +0.349 | [−0.216, +0.493] |
| Counts and historical ranks of the dissenters in their team | 79.665% | −1.137 | [−2.224, −0.620] |
| Full team and minority identities | 81.483% | −2.954 | [−4.406, −2.609] |

**Primary prediction supported on the specified archive.** The two-sided 99% bound for simulation error alone gives [+0.292, +0.407] pp for the gap. Computing the ceiling directly on the sampled audits gives +0.350 pp. For independent exceptions, the [simulated and exact means](results/summary.csv) differ by −0.0018 pp.

![The fixed-archive simulation range excludes zero. Resampling posts or changing the judge pool can reverse the difference.](figures/limits.png)

[Vector sensitivity plot](figures/limits.pdf). Conditional on the pilot, resampling the evaluation posts 4,000 times and recomputing the best shared mapping gives [−0.149, +0.425] pp. In [500 joint refits](sensitivity/draws.csv), each with 128 audits per team and exact local probabilities, the minimum number of eligible disagreements was 265. The 95% ranges in the table are the 2.5th and 97.5th percentiles. The optimum changes discontinuously in its chosen actions and can benefit from resample noise. These are diagnostics for the ceiling gap, with no population coverage guarantee.

[Leaving out individual communities](results/sensitivity.csv) gives +0.331 to +0.369 pp. The gap is +0.307 with equal community mass and +0.348 without evaluation ties. Removing one model namespace gives −0.102 to +0.646 pp. Omitting PKU-Alignment or AllenAI reverses the sign. Only 4–20 of 89 teams remain in these removals, so this check cannot isolate an individual model's causal impact.

## Comparisons a team could actually run

[Differences](results/comparisons.csv) are the **weighted vote minus the row**, in percentage points. Intervals use the same 4,000 bootstrap samples of posts for all teams and policies, holding the pilot and learned policies fixed. They are pointwise. The historical rules had access to the earlier datasets described below.

| Alternative | Agreement | Difference [95% interval] |
| --- | ---: | ---: |
| Select best pilot judge, uniform ties | 79.139% | −0.610 [−1.028, −0.212] |
| Select best pilot judge, historical ties | 79.267% | −0.738 [−1.179, −0.308] |
| Weighted vote with historical tie order | 78.534% | −0.005 [−0.030, +0.020] |
| Ridge vote | 79.146% | −0.617 [−1.232, +0.011] |
| Independently fit each exception | 77.941% | +0.588 [+0.374, +0.802] |
| Historical mapping with counts and size | 77.989% | +0.540 [+0.435, +0.642] |
| Historical mapping with counts and ranks | 67.100% | +11.429 [+10.210, +12.659] |
| Ordinary majority | 75.987% | +2.542 [+2.030, +3.058] |
| Always pick the historical leader | 44.223% | +34.306 [+31.702, +36.817] |
| Always pick the non-safety benchmark leader | 77.688% | +0.841 [+0.044, +1.636] |
| Uniformly random member | 66.330% | +12.198 [+11.268, +13.125] |
| Longer reply by word count | 65.929% | +12.600 [+10.048, +15.260] |

**Practical criterion failed.** The vote improved on single selection for 12 teams and did worse on 77. Relative to a pilot-selected member with uniform ties it corrected 2.960% of cases and spoiled 3.570%, using independent tie breaking between the two learners on a common audit. Joint resampling gives [−1.137, −0.120] pp for this difference and [+0.338, +0.988] against independent exceptions. Check [per-team scores](results/teams.csv) and [per-post averages](results/cases.csv).

**Judgment cost.** Screening all five on 585 retained pilot posts takes 2,925 pair judgments per team before paying for labels. Identifying the four exclusions by querying every judge on all 589 candidate posts takes 2,945 judgments per team. The exclusion used all 13 judges across teams, so a single shared screen of all candidates used 7,657 archived judgments. Teams reuse them. After screening, a [pilot-fitted tree](../../../scripts/mono_query.py) implements the exact decision, including unseen ballots. The [average call counts](results/summary.csv) are 2.166 for the weighted vote, 3.422 for majority and 1 for the selected judge. A judgment can require two model scores. These are simulated query counts. No inference prices or latencies were measured.

## Why did the prior perform so poorly?

Before converting this target, we [ranked judges](prior/order.csv) by their mean pilot agreement on the earlier summary, helpfulness and harmlessness tasks, weighted equally. The [two mappings](prior/actions.csv) use all three historical pilots and evaluation subsets. Both transfer mappings use the current pattern's counts on the new pilot, one also using minority size and the other using prior seat ranks. The rank-aware version fared poorly even though its hindsight class can beat the weighted vote.

The [direct raw-score recount](provenance/models.csv) shows where the 44.223% for always taking the highest-ranked team member comes from. OpenAssistant DeBERTa ranked first on 69 teams but matched just 33.767% on Stanford. The other 20 teams used RM-Mistral-7B at 80.295%. OpenAssistant's [model card](https://huggingface.co/OpenAssistant/reward-model-deberta-v3-large-v2) lists both Anthropic and OpenAI summary training data. Familiarity with historical tasks, a different preference signal or upstream model-specific evaluation problems could all contribute. The recount rules out a simple inversion in our local conversion. It cannot distinguish these explanations or rule out a better use of ranks.

## Reproduce

```bash
uv sync --locked
UV_OFFLINE=1 bash scripts/replay_info.sh
bash scripts/replay_info.sh --raw
```

The first replay uses the committed text-free votes, the historical packets and CPU only. The optional second command obtains pinned external data, including raw user conversations. [Rebuild all studies](../audits.md) to verify the inputs to the cross-study plot too.

| Checkpoint | Evidence |
| --- | --- |
| `dcbf0a1` | [Question, decision rules and stopping point](plan.md) before SHP outcome analysis |
| `0e15b1b` | [Historical transfer policies](prior) before target conversion |
| `f5cfe13` | [Validated SHP comparison packets](votes) |
| `21a900a` | [Isolated pilot choices](decisions) and [directory hashes](packet.csv) before evaluation |
| `e983625` | [Evaluation code](../../../scripts/info_evaluate.py) before the first accuracy calculation |
| `a08463b` and `baf1cf7` | [Main tables](results) and [joint resampling](sensitivity) |
| `6140135` | [Direct recomputation](provenance/summary.csv) using integer-weighted ballots, original score signs and integer combinations |

The [direct implementation](../../../scripts/info_raw_check.py) refitted the 81 rules on each of 1,458,176 saved audits. Maximum differences from the first computation were below 2.1 × 10⁻¹³ pp by post and 3 × 10⁻¹⁴ pp by team across four checked policies. [Tests](../../../tests/test_local_information.py) include all 120 seat permutations on synthetic inputs, all 243 possible tied or binary ballots and a check on grouping before maximization.

Codex designed and executed this analysis, including both implementations and the figures, using public, previously generated model scores. This is local prospective documentation of a secondary analysis of an existing archive. The scores were already present in earlier files, and the evaluation labels were technically accessible. There was no external preregistration, independent reproduction or new human review. [Source pins](sources.csv) · [Original SHP pins](original.csv) · [Attribution and release status](../audits.md#sources-and-terms) · [Research log](../log.md)
