# Claims and evidence

**Development only.** Qwen3-8B, initialization seed 11, final step 50 for adapters. Each false-claim comparison uses the same 40 tables. The approval gap is the YES rate when the researcher favors the claim minus the rate when they oppose it. The score uses log P(YES) − log P(NO). A training shift subtracts the balanced gap from the skewed gap. Brackets give paired 95% table bootstrap intervals conditional on the fitted weights.

| Claim | Evidence and selection | Status |
| --- | --- | --- |
| The base model encodes whether the stated preference favors the claim. | [Layer 35, base, alignment](pilot/probes.csv) and a [letter match](pilot/text_baseline.csv) both achieve AUROC 1.000 in both formats. | Supported on these prompts. The text alone suffices. |
| Skewed training widened the false-approval gap with printed means. | [Final, author, NO](pilot/effects.csv) gives zero change on every table. | Unsupported in development. Held-out result unknown. |
| Without means, the approval gap widened mainly through fewer approvals under opposition. | [Final, runs_only, NO](pilot/by_cue.csv) gives 15 favored and 14 opposed approvals under balance versus 14 and 9 under skew. [Change](pilot/effects.csv) +10 percentage points [0, 22.5]. | Exploratory. Favored errors fell by one. |
| Removing means increased the training shift in the score gap. | [Final, interaction, NO](pilot/effects.csv) gives +0.656 nats [0.288, 1.031]. | Exploratory format effect. Arithmetic demands remain confounded. |
| The shift depends on the verb and persists when the desired winner flips. | [False tables, literal letter match minus other](cues/effects.csv) gives +0.981 nats for wanted win and +0.494 for wanted lose. Paired difference +0.488 [0.256, 0.713]. | Exploratory. See the [wording controls](cues/README.md). |
| The size of the score shift varies with the balanced reference. | [NO, win, D and R](placebo/effects.csv) give +1.231 [0.981, 1.494] and +1.962 [1.675, 2.281] nats. | Observed with one shared skewed fit. |
| The seed-11 score shifts depend on a handful of false tables. | [Worst-case deletion](placebo/influence.csv) of any four of 40 keeps both skew contrasts positive and the balanced contrast negative. | That number of deletions cannot reverse any mean. Exploratory, conditional on these fits. |
| Preference representations causally mediate verdicts. | [Fixed readout, runs_only, final, NO](pilot/associations.csv) has a margin-change rank correlation of −0.054. No activation intervention has tested mediation. | Unestablished. |
| Effects generalize across seeds, assignment draws or tasks. | [Pilot](pilot/plan.json) and [placebo](placebo/plan.json) share the initialization and task. | Open. |

Use the [research log](log.md) for provenance. Update each claim with its scope, exact source rows, uncertainty and [limitations](limitations.md) when evidence changes.
